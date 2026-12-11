//! Reader for safetensors weight files.
//!
//! Model files come from the internet, so every length, offset and shape in
//! the header is checked against the real file size before any tensor byte is
//! read. A malformed file gives an error, never an out-of-range read.

use memmap2::Mmap;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::ops::Range;
use std::path::Path;

pub type Result<T> = std::result::Result<T, String>;

/// Largest header accepted. Real headers are tens of kilobytes.
const MAX_HEADER: u64 = 100 << 20;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Dtype {
    F32,
    BF16,
    /// IEEE half precision, which some large models are published in.
    F16,
    /// Headers of 4-bit blocks: a scale code and a zero point.
    U16,
    I8,
    U8,
    /// A type this engine does not read yet. Bounds are still checked.
    Other,
}

impl Dtype {
    fn size(self) -> Option<usize> {
        match self {
            Dtype::F32 => Some(4),
            Dtype::BF16 | Dtype::F16 | Dtype::U16 => Some(2),
            Dtype::I8 | Dtype::U8 => Some(1),
            Dtype::Other => None,
        }
    }
}

#[derive(Debug)]
struct Tensor {
    dtype: Dtype,
    shape: Vec<usize>,
    /// Byte range within the whole file.
    span: Range<usize>,
}

pub struct Weights {
    map: Mmap,
    tensors: HashMap<String, Tensor>,
}

/// On Linux and Android, read a file that fits comfortably in memory into
/// private memory backed by 2 MB pages instead of mapping it.
///
/// Generation walks every weight once per token. Mapped from the file, that
/// is a quarter of a million 4 KB pages per gigabyte, each a translation miss,
/// and the pages sit wherever the system's file cache put them. Measured on a
/// 16-core EPYC with SmolLM2-1.7B: 4-bit 16.5 -> 26.6 tokens/s, 8-bit 12.9 ->
/// 16.0. Private memory alone gave 22.8; the large pages the rest.
/// `None` means map the file as before: it is large for this device (mixture-
/// of-experts streaming relies on the system dropping pages it can re-read),
/// or the read failed. `DINO_MMAP=1` forces mapping.
// ponytail: private memory cannot be dropped and re-read under memory
// pressure the way file pages can; the half-of-memory limit is the guard.
// Measure on a phone before trusting the threshold there.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn read_private(file: &mut File) -> Option<Mmap> {
    use std::io::Read;
    let len = file.metadata().ok()?.len();
    let ram = crate::pool::physical_memory()?;
    // With a GPU the weights live there after first use; a private copy
    // here would hold the same gigabytes twice. Mapped, they stay as file
    // cache the system can drop.
    if len == 0 || len > ram / 2 || std::env::var_os("DINO_MMAP").is_some_and(|v| v == "1") || crate::device::has_gpu() {
        return None;
    }
    let mut anon = memmap2::MmapMut::map_anon(len as usize).ok()?;
    // Advice only: without large pages this still runs, just slower.
    // (memmap2 offers it on Linux only; Android kernels have it too.)
    #[cfg(target_os = "linux")]
    let _ = anon.advise(memmap2::Advice::HugePage);
    file.read_exact(&mut anon).ok()?;
    anon.make_read_only().ok()
}

impl Drop for Weights {
    fn drop(&mut self) {
        crate::device::forget(self.map.as_ptr() as usize, self.map.len());
    }
}

impl Weights {
    pub fn open(path: &Path) -> Result<Self> {
        #[allow(unused_mut)] // read from only on Linux and Android
        let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        let private = read_private(&mut file);
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let private = None;
        let map = match private {
            Some(map) => map,
            // SAFETY: the mapping is read-only. The file must not be truncated or
            // rewritten while the engine runs; model folders are treated as fixed.
            None => unsafe { Mmap::map(&file) }.map_err(|e| format!("{}: {e}", path.display()))?,
        };
        let tensors = parse(&map).map_err(|e| format!("{}: {e}", path.display()))?;
        crate::device::register(map.as_ptr() as usize, map.len());
        Ok(Self { map, tensors })
    }

    /// Size of the weight file in bytes.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Ask the system to start reading a byte range into memory now, without
    /// waiting for it. Used just before weights are needed, so a range that
    /// is not in memory arrives in one request instead of page by page.
    pub fn will_need(&self, range: &Range<usize>) {
        // Advice only: if the system refuses, the read still happens on use.
        // Windows has no such call here; reads there simply happen on use.
        #[cfg(unix)]
        let _ = self.map.advise_range(memmap2::Advice::WillNeed, range.start, range.len());
        #[cfg(not(unix))]
        let _ = range;
    }

    /// Tell the system a byte range is read in scattered pieces, so reading
    /// ahead past what was asked for is wasted work.
    pub fn random_access(&self, range: &Range<usize>) {
        #[cfg(unix)]
        let _ = self.map.advise_range(memmap2::Advice::Random, range.start, range.len());
        #[cfg(not(unix))]
        let _ = range;
    }

    /// The whole file. Spans returned by `span` index into this.
    pub fn data(&self) -> &[u8] {
        &self.map
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn dtype(&self, name: &str) -> Option<Dtype> {
        self.tensors.get(name).map(|t| t.dtype)
    }

    /// Every tensor name with its shape, sorted by name.
    pub fn shapes(&self) -> Vec<(String, Vec<usize>)> {
        let mut all: Vec<_> = self.tensors.iter().map(|(n, t)| (n.clone(), t.shape.clone())).collect();
        all.sort();
        all
    }

    /// Byte range of a tensor, after checking its type and shape.
    pub fn span(&self, name: &str, dtype: Dtype, shape: &[usize]) -> Result<Range<usize>> {
        let t = self.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
        if t.dtype != dtype {
            return Err(format!("{name}: dtype {:?}, expected {dtype:?}", t.dtype));
        }
        if t.shape != shape {
            return Err(format!("{name}: shape {:?}, expected {shape:?}", t.shape));
        }
        Ok(t.span.clone())
    }

    /// Read a tensor as f32, checking it has exactly the expected shape.
    pub fn f32(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let t = self.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
        if t.shape != shape {
            return Err(format!("{name}: shape {:?}, expected {shape:?}", t.shape));
        }
        let bytes = &self.map[t.span.clone()];
        match t.dtype {
            Dtype::F32 => Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()),
            Dtype::BF16 => Ok(bytes.chunks_exact(2).map(bf16).collect()),
            Dtype::F16 => Ok(bytes.chunks_exact(2).map(|b| f16(u16::from_le_bytes([b[0], b[1]]))).collect()),
            _ => Err(format!("{name}: dtype {:?} cannot be read as f32", t.dtype)),
        }
    }
}

/// Write named f32 tensors as a safetensors file. For small files: the whole
/// file is built in memory.
pub fn write_f32(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Result<()> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, values) in tensors {
        if shape.iter().product::<usize>() != values.len() {
            return Err(format!("{name}: shape {shape:?} does not hold {} values", values.len()));
        }
        let begin = data.len();
        values.iter().for_each(|v| data.extend_from_slice(&v.to_le_bytes()));
        header.insert(name.clone(), serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [begin, data.len()]}));
    }
    let header = serde_json::to_string(&header).map_err(|e| e.to_string())?;
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&data);
    std::fs::write(path, file).map_err(|e| format!("{}: {e}", path.display()))
}

/// Join a model stored as several safetensors files into one at `dst`.
/// Large models are published in pieces; the engine reads a single file.
/// Bytes are copied as they are, one tensor at a time. Each part is
/// deleted as soon as its tensors are copied, so the
/// disk holds the joined file plus one part, not every part twice. A run
/// stopped halfway has lost the parts already copied.
pub fn merge_consuming(parts: &[std::path::PathBuf], dst: &Path) -> Result<()> {
    join(parts, dst, &|_, _| true, true)
}

/// Join, keeping from part `i` only the tensors `keep(i, name)` accepts;
/// the parts stay.
pub fn merge_picking(parts: &[std::path::PathBuf], dst: &Path, keep: &dyn Fn(usize, &str) -> bool) -> Result<()> {
    join(parts, dst, keep, false)
}

fn join(parts: &[std::path::PathBuf], dst: &Path, keep: &dyn Fn(usize, &str) -> bool, consume: bool) -> Result<()> {
    use std::io::Write;
    let mut header = serde_json::Map::new();
    // (part, byte range in that part) in the order the data will be written.
    let mut plan = Vec::new();
    let mut maps = Vec::new();
    let mut offset = 0usize;
    for path in parts {
        let at = |e: String| format!("{}: {e}", path.display());
        let file = File::open(path).map_err(|e| at(e.to_string()))?;
        // SAFETY: read-only mapping of a file nothing else is writing.
        let map = unsafe { Mmap::map(&file) }.map_err(|e| at(e.to_string()))?;
        // `parse` checks every range lies inside the file.
        let mut tensors: Vec<_> = parse(&map).map_err(at)?.into_iter().collect();
        tensors.sort_by_key(|(_, t)| t.span.start);
        let n = u64::from_le_bytes(map[..8].try_into().unwrap()) as usize;
        let raw: serde_json::Map<String, Value> = serde_json::from_slice(&map[8..8 + n]).map_err(|e| at(e.to_string()))?;
        for (name, tensor) in tensors {
            if !keep(maps.len(), &name) {
                continue;
            }
            let entry = serde_json::json!({"dtype": raw[&name]["dtype"], "shape": tensor.shape, "data_offsets": [offset, offset + tensor.span.len()]});
            if header.insert(name.clone(), entry).is_some() {
                return Err(at(format!("tensor {name} is also in an earlier file")));
            }
            offset += tensor.span.len();
            plan.push((maps.len(), tensor.span));
        }
        maps.push(Some(map));
    }
    let mut text = serde_json::to_string(&header).map_err(|e| e.to_string())?;
    while text.len() % 8 != 0 {
        text.push(' ');
    }
    // Write beside the target and rename, so a stopped run leaves no half file.
    let tmp = dst.with_extension("tmp");
    let io = |e: std::io::Error| format!("{}: {e}", tmp.display());
    let mut out = std::io::BufWriter::new(File::create(&tmp).map_err(io)?);
    out.write_all(&(text.len() as u64).to_le_bytes()).map_err(io)?;
    out.write_all(text.as_bytes()).map_err(io)?;
    // Data goes out part by part, in order, so a part is done once the
    // next one starts.
    let done = |part: usize, maps: &mut Vec<Option<Mmap>>| -> Result<()> {
        if consume {
            maps[part] = None;
            std::fs::remove_file(&parts[part]).map_err(|e| format!("{}: {e}", parts[part].display()))?;
        }
        Ok(())
    };
    let mut current = 0;
    for (part, span) in plan {
        while current < part {
            done(current, &mut maps)?;
            current += 1;
        }
        out.write_all(&maps[part].as_ref().unwrap()[span]).map_err(io)?;
    }
    while current < parts.len() {
        done(current, &mut maps)?;
        current += 1;
    }
    out.flush().map_err(io)?;
    drop(out);
    std::fs::rename(&tmp, dst).map_err(|e| format!("{}: {e}", dst.display()))
}

/// IEEE half precision to f32: 1 sign bit, 5 exponent bits, 10 fraction bits.
pub fn f16(bits: u16) -> f32 {
    let sign = if bits >> 15 == 1 { -1.0 } else { 1.0 };
    let (exponent, fraction) = ((bits >> 10) & 31, (bits & 1023) as f32);
    sign * match exponent {
        0 => fraction * 2f32.powi(-24), // zero and the tiny values below 2^-14
        31 => if fraction == 0.0 { f32::INFINITY } else { f32::NAN },
        e => (1.0 + fraction / 1024.0) * 2f32.powi(e as i32 - 15),
    }
}

/// bfloat16 is the top 16 bits of an f32.
#[inline(always)]
pub fn bf16(b: &[u8]) -> f32 {
    f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)
}

/// Parse and validate the header of a safetensors file held in `bytes`.
fn parse(bytes: &[u8]) -> Result<HashMap<String, Tensor>> {
    let len = bytes.len() as u64;
    if len < 8 {
        return Err("file shorter than its 8-byte header length".into());
    }
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    if n > MAX_HEADER || n > len - 8 {
        return Err(format!("header length {n} does not fit the file ({len} bytes)"));
    }
    let data_start = 8 + n as usize;
    let data_len = bytes.len() - data_start;
    let header: serde_json::Map<String, Value> =
        serde_json::from_slice(&bytes[8..data_start]).map_err(|e| format!("bad header: {e}"))?;

    let mut tensors = HashMap::new();
    for (name, v) in header {
        if name == "__metadata__" {
            continue;
        }
        let bad = |what: &str| format!("tensor {name}: {what}");
        let dtype = match v["dtype"].as_str().ok_or_else(|| bad("no dtype"))? {
            "F32" => Dtype::F32,
            "BF16" => Dtype::BF16,
            "F16" => Dtype::F16,
            "U16" => Dtype::U16,
            "I8" => Dtype::I8,
            "U8" => Dtype::U8,
            _ => Dtype::Other,
        };
        let shape = v["shape"]
            .as_array()
            .ok_or_else(|| bad("no shape"))?
            .iter()
            .map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()))
            .collect::<Option<Vec<usize>>>()
            .ok_or_else(|| bad("bad shape"))?;
        let offsets = v["data_offsets"].as_array().ok_or_else(|| bad("no data_offsets"))?;
        let off = |i: usize| offsets.get(i).and_then(Value::as_u64).and_then(|o| usize::try_from(o).ok());
        let (begin, end) = match (off(0), off(1)) {
            (Some(b), Some(e)) if b <= e && e <= data_len => (b, e),
            _ => return Err(bad("data_offsets outside the file")),
        };
        if let Some(size) = dtype.size() {
            let want = shape
                .iter()
                .try_fold(size, |acc: usize, &d| acc.checked_mul(d))
                .ok_or_else(|| bad("shape overflows"))?;
            if want != end - begin {
                return Err(bad("shape does not match its byte range"));
            }
        }
        tensors.insert(name, Tensor { dtype, shape, span: data_start + begin..data_start + end });
    }
    Ok(tensors)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_precision_values_convert_exactly() {
        for (bits, want) in [(0x0000u16, 0.0f32), (0x3C00, 1.0), (0xC000, -2.0), (0x3555, 0.33325195), (0x7BFF, 65504.0), (0x0001, 5.9604645e-8), (0x0400, 6.1035156e-5), (0x7C00, f32::INFINITY)] {
            assert_eq!(f16(bits), want, "{bits:#06x}");
        }
        assert!(f16(0x7E00).is_nan());
        assert!(f16(0x8000) == 0.0 && f16(0x8000).is_sign_negative());
    }

    fn file(header: &str, data: &[u8]) -> Vec<u8> {
        let mut f = (header.len() as u64).to_le_bytes().to_vec();
        f.extend_from_slice(header.as_bytes());
        f.extend_from_slice(data);
        f
    }

    #[test]
    fn reads_a_valid_tensor() {
        let f = file(r#"{"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#, &[0x80, 0x3F, 0, 0xC0]);
        let t = &parse(&f).unwrap()["w"];
        assert_eq!((t.dtype, t.shape.as_slice(), t.span.len()), (Dtype::BF16, &[2usize][..], 4));
        assert_eq!((bf16(&f[t.span.start..]), bf16(&f[t.span.start + 2..])), (1.0, -2.0));
    }

    #[test]
    fn rejects_malformed_files() {
        let cases: &[(&str, Vec<u8>)] = &[
            ("too short", vec![1, 2, 3]),
            ("header longer than file", {
                let mut f = 999u64.to_le_bytes().to_vec();
                f.extend_from_slice(b"{}");
                f
            }),
            ("not json", file("nope", &[])),
            ("offsets past end", file(r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#, &[0; 4])),
            ("begin after end", file(r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}"#, &[0; 4])),
            ("shape disagrees with bytes", file(r#"{"w":{"dtype":"F32","shape":[3],"data_offsets":[0,4]}}"#, &[0; 4])),
            (
                "shape overflows",
                file(r#"{"w":{"dtype":"F32","shape":[18446744073709551615,8],"data_offsets":[0,4]}}"#, &[0; 4]),
            ),
        ];
        for (what, bytes) in cases {
            assert!(parse(bytes).is_err(), "accepted a file that is {what}");
        }
    }
}
