//! Sound for the speech model: reading a WAV file, and turning samples into
//! the log-mel picture Whisper takes, computed as Hugging Face's
//! `WhisperFeatureExtractor` computes it.
//!
//! Sound files are untrusted input: every size in a header is checked
//! against the bytes really present before anything is read or allocated.

use crate::weights::Result;
use std::path::Path;

/// Samples per second the model hears.
pub const RATE: usize = 16_000;
/// Samples between the starts of two neighbouring frames.
pub const HOP: usize = 160;
/// Samples in one frame, and the frequencies it is split into.
const FRAME: usize = 400;
const BINS: usize = FRAME / 2 + 1;

/// Read a WAV file as one channel at 16 kHz, values in -1..1.
pub fn read_wav(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (rate, samples) = parse_wav(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(resample(samples, rate))
}

/// The sample rate and the samples of a WAV file, channels averaged into one.
/// Reads 16-bit integers and 32-bit floats; anything else is refused.
fn parse_wav(b: &[u8]) -> Result<(usize, Vec<f32>)> {
    if b.len() < 12 || &b[..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("not a WAV file".into());
    }
    let u16_at = |b: &[u8], i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
    // (encoding, channels, rate, bits per sample), once the format part is seen.
    let mut format = None;
    // The file is a list of parts: a four-letter name, a length, the content.
    let mut at = 12usize;
    loop {
        let head = at.checked_add(8).and_then(|end| b.get(at..end)).ok_or("WAV file ends before any sound data")?;
        let size = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
        let rest = &b[at + 8..];
        match &head[..4] {
            b"fmt " => {
                let f = rest.get(..size).filter(|f| f.len() >= 16).ok_or("WAV format part is cut short")?;
                // "Extensible" files keep the real encoding further in.
                let encoding = match u16_at(f, 0) {
                    0xFFFE if f.len() >= 26 => u16_at(f, 24),
                    other => other,
                };
                format = Some((encoding, u16_at(f, 2) as usize, u32::from_le_bytes([f[4], f[5], f[6], f[7]]) as usize, u16_at(f, 14)));
            }
            b"data" => {
                let (encoding, channels, rate, bits) = format.ok_or("WAV sound data comes before its format")?;
                // Below 4 kHz is not speech, and would let a small file ask
                // for a large buffer when stretched to 16 kHz.
                if channels == 0 || !(4000..=384_000).contains(&rate) {
                    return Err(format!("unsupported WAV file: {channels} channels at {rate} Hz"));
                }
                // Recorders that are cut off leave a length longer than the
                // file (or zero-filled); what is really there is used.
                let data = &rest[..size.min(rest.len())];
                let one: fn(&[u8]) -> f32 = match (encoding, bits) {
                    (1, 16) => |s| i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
                    // A file may hold anything, including values that are not
                    // numbers; those would spread through every later sum.
                    (3, 32) => |s| Some(f32::from_le_bytes([s[0], s[1], s[2], s[3]])).filter(|v| v.is_finite()).map_or(0.0, |v| v.clamp(-1.0, 1.0)),
                    _ => return Err(format!("unsupported WAV encoding (format {encoding}, {bits} bits); convert to 16-bit PCM")),
                };
                let width = bits as usize / 8;
                let samples = data.chunks_exact(width * channels).map(|frame| frame.chunks_exact(width).map(one).sum::<f32>() / channels as f32).collect();
                return Ok((rate, samples));
            }
            _ => {}
        }
        // Parts start on even offsets.
        at = (at + 8).saturating_add(size).saturating_add(size & 1);
    }
}

/// Change the sample rate to 16 kHz.
///
// ponytail: straight lines between neighbouring samples, with no filtering.
// Slowing down from a higher rate (44.1 or 48 kHz) folds sound above 8 kHz
// back into the speech range as faint noise. Upgrade: a windowed-sinc filter.
fn resample(samples: Vec<f32>, rate: usize) -> Vec<f32> {
    if rate == RATE || samples.is_empty() {
        return samples;
    }
    let n = (samples.len() as u64 * RATE as u64 / rate as u64) as usize;
    (0..n)
        .map(|i| {
            let at = i as f64 * rate as f64 / RATE as f64;
            let j = (at as usize).min(samples.len() - 1);
            let (a, b) = (samples[j], samples[(j + 1).min(samples.len() - 1)]);
            a + (b - a) * (at - j as f64) as f32
        })
        .collect()
}

/// Turns samples into log-mel features. Holds the tables that depend only on
/// the number of mel bands.
pub struct Mel {
    bands: usize,
    /// For each frequency, the frame's window times one turn of cosine and
    /// sine at that frequency: `[BINS, FRAME]` each.
    cos: Vec<f64>,
    sin: Vec<f64>,
    /// How much of each frequency goes into each band: `[bands, BINS]`.
    filters: Vec<f64>,
}

impl Mel {
    pub fn new(bands: usize) -> Self {
        use std::f64::consts::PI;
        // The window fades each frame in and out (Hann, periodic form).
        let window: Vec<f64> = (0..FRAME).map(|n| 0.5 - 0.5 * (2.0 * PI * n as f64 / FRAME as f64).cos()).collect();
        let turn = |k: usize, n: usize| 2.0 * PI * ((k * n) % FRAME) as f64 / FRAME as f64;
        let table = |wave: fn(f64) -> f64| (0..BINS).flat_map(|k| (0..FRAME).map(move |n| (k, n))).map(|(k, n)| window[n] * wave(turn(k, n))).collect();

        // Bands are triangles, evenly spaced on the mel scale (Slaney's:
        // straight up to 1 kHz, logarithmic above) from 0 to 8 kHz, each
        // scaled to the same area.
        let step = 6.4f64.ln() / 27.0;
        let to_mel = |hz: f64| if hz >= 1000.0 { 15.0 + (hz / 1000.0).ln() / step } else { 3.0 * hz / 200.0 };
        let to_hz = |mel: f64| if mel >= 15.0 { 1000.0 * (step * (mel - 15.0)).exp() } else { 200.0 * mel / 3.0 };
        let top = to_mel(RATE as f64 / 2.0);
        let edges: Vec<f64> = (0..bands + 2).map(|i| to_hz(top * i as f64 / (bands + 1) as f64)).collect();
        let mut filters = vec![0f64; bands * BINS];
        for (band, row) in filters.chunks_exact_mut(BINS).enumerate() {
            let (low, mid, high) = (edges[band], edges[band + 1], edges[band + 2]);
            for (k, weight) in row.iter_mut().enumerate() {
                let hz = k as f64 * RATE as f64 / FRAME as f64;
                *weight = ((hz - low) / (mid - low)).min((high - hz) / (high - mid)).max(0.0) * 2.0 / (high - low);
            }
        }
        Self { bands, cos: table(f64::cos), sin: table(f64::sin), filters }
    }

    /// Features of one window of sound: `frames` frames of `bands` values,
    /// frame after frame. Samples beyond the window are ignored and a short
    /// window is filled with silence, as the model was trained.
    ///
    /// Each frame's spectrum is computed directly, frequency by frequency
    /// (201 x 400 products), in double precision; frames of pure silence are
    /// skipped. Measured at well under half a second for 30 seconds of sound,
    /// so there is no fast Fourier transform here.
    pub fn features(&self, samples: &[f32], frames: usize) -> Vec<f32> {
        let length = frames * HOP;
        // The window with half a frame mirrored on at each end, so frame
        // `t` is centred on sample `t * HOP`.
        let half = FRAME / 2;
        let sample = |i: usize| samples.get(i).map_or(0.0, |&v| v as f64);
        let padded: Vec<f64> = (0..length + FRAME)
            .map(|i| match i {
                _ if i < half => sample(half - i),
                _ if i < half + length => sample(i - half),
                _ => sample(2 * (length - 1) + half - i),
            })
            .collect();

        let mut power = [0f64; BINS];
        let mut out = Vec::with_capacity(frames * self.bands);
        for frame in (0..frames).map(|t| &padded[t * HOP..][..FRAME]) {
            if frame.iter().all(|&v| v == 0.0) {
                power.fill(0.0);
            } else {
                for (k, p) in power.iter_mut().enumerate() {
                    let (re, im) = (dot(frame, &self.cos[k * FRAME..][..FRAME]), dot(frame, &self.sin[k * FRAME..][..FRAME]));
                    *p = re * re + im * im;
                }
            }
            out.extend(self.filters.chunks_exact(BINS).map(|band| dot(band, &power).max(1e-10).log10() as f32));
        }
        // Nothing more than 8 below the loudest value, then into about -1..1.
        let floor = out.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 8.0;
        out.iter_mut().for_each(|v| *v = (v.max(floor) + 4.0) / 4.0);
        out
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    // Four running sums let the compiler use vector instructions.
    let mut acc = [0f64; 4];
    let (ac, bc) = (a.chunks_exact(4), b.chunks_exact(4));
    let tail: f64 = ac.remainder().iter().zip(bc.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ac.zip(bc) {
        for i in 0..4 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f64>() + tail
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A WAV file made in memory.
    fn wav(encoding: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let mut f = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0".to_vec();
        f.extend_from_slice(&encoding.to_le_bytes());
        f.extend_from_slice(&channels.to_le_bytes());
        f.extend_from_slice(&rate.to_le_bytes());
        f.extend_from_slice(&[0; 6]); // byte rate and frame size: not used
        f.extend_from_slice(&bits.to_le_bytes());
        // A part the reader must step over, of odd length to test the padding.
        f.extend_from_slice(b"LIST\x03\0\0\0abc\0data");
        f.extend_from_slice(&(data.len() as u32).to_le_bytes());
        f.extend_from_slice(data);
        f
    }

    fn pcm(values: &[i16]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn reads_one_channel_two_channels_and_floats() {
        let (rate, samples) = parse_wav(&wav(1, 1, 16000, 16, &pcm(&[0, 16384, -32768, 32767]))).unwrap();
        assert_eq!((rate, samples), (16000, vec![0.0, 0.5, -1.0, 32767.0 / 32768.0]));

        // Two channels are averaged; a last frame with one channel missing is dropped.
        let (_, samples) = parse_wav(&wav(1, 2, 16000, 16, &pcm(&[16384, 0, -16384, -16384, 5]))).unwrap();
        assert_eq!(samples, vec![0.25, -0.5]);

        // Floats, with values no sound has made harmless.
        let floats: Vec<u8> = [0.25f32, f32::NAN, 7.0, f32::NEG_INFINITY].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(parse_wav(&wav(3, 1, 16000, 32, &floats)).unwrap().1, vec![0.25, 0.0, 1.0, 0.0]);

        // A data length beyond the end of the file gives what is there.
        let mut cut = wav(1, 1, 16000, 16, &pcm(&[1, 2, 3]));
        let n = cut.len();
        cut[n - 10..n - 6].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(parse_wav(&cut).unwrap().1.len(), 3);
    }

    #[test]
    fn other_sample_rates_are_stretched_to_16_khz() {
        // A ramp stays a ramp at either rate, and keeps its duration.
        let ramp: Vec<f32> = (0..800).map(|i| i as f32 / 800.0).collect();
        let slow = resample(ramp.clone(), 8000);
        assert_eq!(slow.len(), 1600);
        assert!(slow.iter().enumerate().all(|(i, v)| (v - (i as f32 / 1600.0).min(799.0 / 800.0)).abs() < 1e-6));
        let fast = resample(ramp, 48000);
        assert_eq!(fast.len(), 266);
        assert!(fast.iter().enumerate().all(|(i, v)| (v - i as f32 * 3.0 / 800.0).abs() < 1e-6));
        assert!(resample(Vec::new(), 8000).is_empty());

        // Through a file: half a second at 8 kHz is half a second at 16 kHz.
        let dir = std::env::temp_dir().join(format!("dino-test-{}-wav", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.wav"), wav(1, 2, 8000, 16, &pcm(&[100; 8000]))).unwrap();
        assert_eq!(read_wav(&dir.join("a.wav")).unwrap().len(), 8000);
        assert!(read_wav(&dir.join("missing.wav")).is_err());
    }

    #[test]
    fn malformed_files_are_refused_without_a_crash() {
        let good = wav(1, 1, 16000, 16, &pcm(&[1, 2, 3, 4]));
        assert!(parse_wav(&good).is_ok());
        // Cut anywhere before the sound data begins.
        for n in 0..good.len() - 8 {
            assert!(parse_wav(&good[..n]).is_err(), "accepted a file cut to {n} bytes");
        }
        // Every single byte of the header changed to every extreme: an error
        // or some samples, never a crash or a huge buffer.
        for i in 0..good.len() {
            for value in [0u8, 1, 0x7F, 0xFF] {
                let mut bad = good.clone();
                bad[i] = value;
                let _ = parse_wav(&bad).map(|(rate, samples)| resample(samples, rate));
            }
        }
        let cases: [(&str, Vec<u8>); 7] = [
            ("not a WAV file", b"RIFF\0\0\0\0AVI LIST".to_vec()),
            ("8-bit", wav(1, 1, 16000, 8, &[0; 8])),
            ("24-bit", wav(1, 1, 16000, 24, &[0; 12])),
            ("compressed", wav(85, 1, 16000, 16, &[0; 8])),
            ("no channels", wav(1, 0, 16000, 16, &[0; 8])),
            ("rate of zero", wav(1, 1, 0, 16, &[0; 8])),
            ("rate of 1 Hz", wav(1, 1, 1, 16, &[0; 8])),
        ];
        for (what, bytes) in cases {
            assert!(parse_wav(&bytes).is_err(), "accepted a file that is {what}");
        }
        // A format part that claims to be longer than the file.
        let mut long = good.clone();
        long[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(parse_wav(&long).is_err());
        // Sound data with no format before it.
        assert!(parse_wav(b"RIFF\0\0\0\0WAVEdata\x02\0\0\0\0\0").is_err());
    }
}
