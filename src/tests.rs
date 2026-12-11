//! End-to-end checks on a tiny made-up model, so they run with no download.
//!
//! They prove the parts agree with each other: cache against recompute,
//! quantized kernels against plain f32 on the same stored values, threads
//! against one thread, saved state against live state. They do not prove the
//! forward pass is the right maths; `dino check` against the Python reference
//! does that and needs a real model.

use crate::model::{Model, Session, Variant};
use crate::quant::{self, Bits};
use std::path::{Path, PathBuf};

const D: usize = 64;
const M: usize = 128;
const LAYERS: usize = 2;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const VOCAB: usize = 96;
const KVD: usize = D / HEADS * KV_HEADS;

type Tensor = (String, Vec<usize>, Vec<f32>);

/// Deterministic made-up weights for a small Llama-style model.
fn tensors() -> Vec<Tensor> {
    let mut seed = 0x2545_F491u32;
    let mut make = |name: String, shape: &[usize]| -> Tensor {
        let n = shape.iter().product();
        let values = (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let unit = (seed >> 8) as f32 / (1 << 24) as f32 - 0.5;
                // Norm weights sit near 1, matrices near 0.
                if shape.len() == 1 { 1.0 + unit * 0.2 } else { unit * 0.4 }
            })
            .collect();
        (name, shape.to_vec(), values)
    };
    let mut all = vec![make("model.embed_tokens.weight".into(), &[VOCAB, D]), make("model.norm.weight".into(), &[D])];
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}.");
        for (name, shape) in [
            ("input_layernorm.weight", vec![D]),
            ("self_attn.q_proj.weight", vec![D, D]),
            ("self_attn.k_proj.weight", vec![KVD, D]),
            ("self_attn.v_proj.weight", vec![KVD, D]),
            ("self_attn.o_proj.weight", vec![D, D]),
            ("post_attention_layernorm.weight", vec![D]),
            ("mlp.gate_proj.weight", vec![M, D]),
            ("mlp.up_proj.weight", vec![M, D]),
            ("mlp.down_proj.weight", vec![D, M]),
        ] {
            all.push(make(format!("{p}{name}"), &shape));
        }
    }
    all
}

/// A fresh folder under the system temp directory holding a model made of `tensors`.
fn write_model(name: &str, tensors: &[Tensor]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dino-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let config = serde_json::json!({
        "model_type": "llama", "hidden_size": D, "intermediate_size": M, "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "vocab_size": VOCAB,
        "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "eos_token_id": 0,
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    crate::weights::write_f32(&dir.join("model.safetensors"), tensors).unwrap();
    dir
}

const IDS: [u32; 8] = [5, 17, 3, 90, 41, 41, 7, 62];

/// Feed `ids` to a session and return the logits after each one.
fn feed(model: &Model, session: &mut Session, ids: &[u32]) -> Vec<Vec<f32>> {
    let mut row = vec![0f32; D];
    ids.iter()
        .map(|&id| {
            let mut logits = vec![0f32; VOCAB];
            model.embed_row(id, &mut row).unwrap();
            session.step(&row, Some(&mut logits)).unwrap();
            logits
        })
        .collect()
}

fn max_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn load(dir: &Path, variant: Variant) -> Model {
    Model::load(dir, variant).unwrap_or_else(|e| panic!("{e}"))
}

#[test]
fn truncating_the_cache_equals_never_having_fed_those_tokens() {
    let dir = write_model("truncate", &tensors());
    let model = load(&dir, Variant::F32);
    let want = feed(&model, &mut Session::new(&model, 16), &IDS);
    assert!(want.iter().flatten().all(|v| v.is_finite()), "logits must be finite");
    assert!(max_diff(&want[..1], &want[1..2]) > 1e-3, "logits should change from token to token");

    let mut session = Session::new(&model, 16);
    feed(&model, &mut session, &[5, 17, 3, 90, 1, 2, 3]); // wrong continuation after four tokens
    session.truncate(4);
    assert_eq!(session.pos(), 4);
    let got = feed(&model, &mut session, &IDS[4..]);
    assert_eq!(got, want[4..], "state after truncate must equal a fresh run");
}

#[test]
fn quantized_kernels_match_f32_on_the_stored_values() {
    if cpu_only("quantized_kernels_match_f32_on_the_stored_values") {
        return;
    }
    let original = tensors();
    for (bits, name) in [(Bits::Q8, "q8"), (Bits::Q4, "q4"), (Bits::Q3, "q3")] {
        let variant = Variant::Q(bits);
        let dir = write_model(name, &original);
        quant::quantize_file(&dir.join("model.safetensors"), &dir.join(variant.file()), &|_| bits, None).unwrap();

        // A full-precision model holding exactly the values the quantizer stored.
        let stored: Vec<Tensor> = original
            .iter()
            .map(|(n, shape, w)| {
                let mut back = w.clone();
                if shape.len() == 2 {
                    let (q, s) = quant::quantize(w, bits, None);
                    quant::dequantize_row(&q, &s, bits, &mut back);
                }
                (n.clone(), shape.clone(), back)
            })
            .collect();
        let stored_dir = write_model(&format!("{name}-stored"), &stored);

        let (quantized, plain) = (load(&dir, variant), load(&stored_dir, Variant::F32));
        let got = feed(&quantized, &mut Session::new(&quantized, 16), &IDS);
        let want = feed(&plain, &mut Session::new(&plain, 16), &IDS);
        let diff = max_diff(&got, &want);
        assert!(diff < 1e-4, "{name}: quantized path differs from f32 on the same values by {diff}");

        let full = load(&dir, Variant::F32);
        let exact = feed(&full, &mut Session::new(&full, 16), &IDS);
        assert!(max_diff(&got, &exact) > diff, "{name}: quantizing should change the logits a little");
        assert!(quantized.bytes_per_token() < full.bytes_per_token() / 3, "{name}: quantized weights should be much smaller");

        // Q3 keeps f32 inputs. Q8 and Q4 round them with the fast kernels.
        quantized.set_fast(true);
        let fast = feed(&quantized, &mut Session::new(&quantized, 16), &IDS);
        if bits == Bits::Q3 {
            assert_eq!(fast, got, "q3 keeps f32 inputs with the fast setting");
            let weights = crate::weights::Weights::open(&dir.join(variant.file())).unwrap();
            let invalid = crate::model::Mat::load(&weights, "model.embed_tokens.weight", VOCAB, D + 1);
            assert!(matches!(invalid, Err(message) if message.contains("do not fit 32-weight blocks")));
            let mut embedded = vec![0.0; (IDS.len() - 1) * D];
            for (&id, row) in IDS.iter().zip(embedded.chunks_exact_mut(D)) {
                quantized.embed_row(id, row).unwrap();
            }
            let mut session = Session::new(&quantized, 16);
            let mut logits = vec![0.0; VOCAB];
            session.prefill(&embedded, Some(&mut logits)).unwrap();
            let expected = std::slice::from_ref(&want[IDS.len() - 2]);
            assert!(max_diff(&[logits], expected) < 1e-4, "q3 prompt reading differs from f32 on the same values");
            continue;
        }
        let fast_diff = max_diff(&fast, &got);
        let size = got.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
        println!("{name}: fast kernel max logit diff {fast_diff:.2e} on logits up to {size:.2}");
        assert!(fast_diff > 0.0, "{name}: fast kernels should not be bit-identical to exact");
        // Loose on purpose: this only catches a broken kernel. The exact error
        // bound is tested in quant.rs; real drift is measured by `dino check`.
        assert!(fast_diff < size * 0.1, "{name}: fast kernels drift {fast_diff} on logits up to {size}");
    }
}

#[test]
fn threads_give_the_same_logits_as_one_thread() {
    let dir = write_model("threads", &tensors());
    let mut model = load(&dir, Variant::F32);
    model.set_threads(1);
    let want = feed(&model, &mut Session::new(&model, 16), &IDS);
    model.set_threads(3);
    model.par_min = 0; // force even these tiny matrices onto threads
    let got = feed(&model, &mut Session::new(&model, 16), &IDS);
    assert_eq!(got, want);
}

#[test]
fn saved_cache_restores_the_same_state() {
    let dir = write_model("save", &tensors());
    let model = load(&dir, Variant::F32);
    let mut live = Session::new(&model, 16);
    feed(&model, &mut live, &IDS[..5]);
    let file = dir.join("state.kv");
    live.save(&file).unwrap();

    let mut restored = Session::new(&model, 16);
    restored.load(&file).unwrap();
    assert_eq!(restored.pos(), 5);
    assert_eq!(feed(&model, &mut restored, &IDS[5..]), feed(&model, &mut live, &IDS[5..]));

    // Damaged or mismatched files are refused and leave the session usable.
    let bytes = std::fs::read(&file).unwrap();
    let mut too_small = Session::new(&model, 4);
    assert!(too_small.load(&file).is_err(), "cache longer than the context limit must be refused");
    std::fs::write(&file, &bytes[..bytes.len() - 4]).unwrap();
    assert!(restored.load(&file).is_err(), "cut-off file must be refused");
    std::fs::write(&file, b"not a cache").unwrap();
    assert!(restored.load(&file).is_err(), "foreign file must be refused");
    assert_eq!(restored.pos(), 8, "a refused load must not change the session");
}

#[test]
fn context_limit_is_an_error_not_a_crash() {
    let dir = write_model("ctx", &tensors());
    let model = load(&dir, Variant::F32);
    let mut session = Session::new(&model, 2);
    feed(&model, &mut session, &IDS[..2]);
    assert!(session.step(&vec![0.0; D], None).is_err());
    assert!(model.embed_row(VOCAB as u32, &mut vec![0.0; D]).is_err(), "token id past the vocabulary must be refused");
}

#[test]
fn prefix_hashes_agree_on_shared_prefixes_only() {
    let (a, b) = (crate::engine::prefix_hashes(1, &[4, 5, 6, 7]), crate::engine::prefix_hashes(1, &[4, 5, 9, 7]));
    assert_eq!(a[..2], b[..2]);
    assert!(a[2] != b[2] && a[3] != b[3]);
    assert_ne!(a[0], crate::engine::prefix_hashes(2, &[4])[0], "a different model must not share cache files");
}

#[test]
fn bench_runs_and_records_a_line() {
    let dir = write_model("bench", &tensors());
    let history = dir.join("history.jsonl");
    for _ in 0..2 {
        assert!(super::bench(&dir, Variant::F32, true, 256, 8, &history, 1 << 20).unwrap());
    }
    let text = std::fs::read_to_string(&history).unwrap();
    let lines: Vec<serde_json::Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.len(), 2, "each run appends one line");
    assert!(lines[0]["gen_tps"].as_f64().unwrap() > 0.0 && lines[0]["bytes_per_token"].as_u64().unwrap() > 0);
    assert!(super::bench(&dir, Variant::F32, true, 64, 8, &history, 1 << 20).is_err(), "workload larger than the context must be refused");
}

#[test]
fn calibration_records_every_matrix_and_changes_the_quantized_file() {
    if cpu_only("calibration_records_every_matrix_and_changes_the_quantized_file") {
        return;
    }
    let dir = write_model("calib", &tensors());
    let model = load(&dir, Variant::F32);
    let ids: Vec<u32> = (0..40).map(|i| (i * 37 % VOCAB) as u32).collect();
    let calib = super::calibrate(&model, &ids, 16).unwrap();
    assert_eq!(calib.steps(), 40, "every token is recorded, across passes");
    assert!(super::calibrate(&model, &[], 16).is_err());

    // One entry per quantized matrix, as long as that matrix's rows, all positive.
    let importance = calib.tensors(&model);
    for (name, shape, _) in tensors().iter().filter(|t| t.1.len() == 2) {
        let (_, imp_shape, values) = importance.iter().find(|t| &t.0 == name).unwrap_or_else(|| panic!("no importance for {name}"));
        assert_eq!(imp_shape, &shape[1..], "{name}");
        assert!(values.iter().all(|v| v.is_finite() && *v > 0.0), "{name}");
    }

    // Recording must not change what the model computes.
    let mut recorded = Session::new(&model, 16);
    recorded.calib = Some(crate::model::Calib::new(&model.cfg));
    assert_eq!(feed(&model, &mut recorded, &IDS), feed(&model, &mut Session::new(&model, 16), &IDS));

    // Quantizing with the record gives a different, still valid, model.
    let file = dir.join("importance.safetensors");
    crate::weights::write_f32(&file, &importance).unwrap();
    let variant = Variant::Q(Bits::Q4);
    let (src, dst) = (dir.join("model.safetensors"), dir.join(variant.file()));
    quant::quantize_file(&src, &dst, &|_| Bits::Q4, None).unwrap();
    let plain_bytes = std::fs::read(&dst).unwrap();
    let plain = feed(&load(&dir, variant), &mut Session::new(&load(&dir, variant), 16), &IDS);
    quant::quantize_file(&src, &dst, &|_| Bits::Q4, Some(&crate::weights::Weights::open(&file).unwrap())).unwrap();
    assert_ne!(std::fs::read(&dst).unwrap(), plain_bytes, "calibration should change some scales");
    // The calibrated file must compute exactly what its stored values say:
    // integers times block scale times column factor.
    let imp_file = crate::weights::Weights::open(&file).unwrap();
    let stored: Vec<Tensor> = tensors()
        .into_iter()
        .map(|(n, shape, w)| {
            if shape.len() != 2 {
                return (n, shape, w);
            }
            let imp = imp_file.f32(&n, &shape[1..]).unwrap();
            let m = quant::quantize_matrix(&w, shape[1], Bits::Q4, Some(&imp));
            let mut back = vec![0f32; w.len()];
            quant::dequantize_row(&m.q, &m.s, Bits::Q4, &mut back);
            let col = m.col.expect("calibrated matrices carry column factors");
            back.iter_mut().enumerate().for_each(|(i, v)| *v *= col[i % shape[1]]);
            (n, shape, back)
        })
        .collect();
    let stored_model = load(&write_model("calib-stored", &stored), Variant::F32);
    let aware_model = load(&dir, variant);
    let want = feed(&stored_model, &mut Session::new(&stored_model, 16), &IDS);
    let diff = max_diff(&feed(&aware_model, &mut Session::new(&aware_model, 16), &IDS), &want);
    assert!(diff < 1e-4, "calibrated quantized path differs from f32 on the same values by {diff}");

    let aware = feed(&aware_model, &mut Session::new(&aware_model, 16), &IDS);
    let exact = feed(&model, &mut Session::new(&model, 16), &IDS);
    println!("max logit error against f32: plain {:.3e}, calibrated {:.3e}", max_diff(&plain, &exact), max_diff(&aware, &exact));
    assert!(max_diff(&aware, &exact) < max_diff(&plain, &exact) * 2.0, "calibrated quantization should stay close to f32");
}

#[test]
fn mixed_precision_file_keeps_each_matrix_at_its_own_bits() {
    let original = tensors();
    let dir = write_model("mix", &original);
    let src = dir.join("model.safetensors");
    let bits_for = |name: &str| {
        if name.contains("q_proj") {
            Bits::Q3
        } else if name.contains("embed") {
            Bits::Q4
        } else {
            Bits::Q8
        }
    };
    quant::quantize_file(&src, &dir.join(Variant::Mix.file()), &bits_for, None).unwrap();
    for bits in [Bits::Q4, Bits::Q8] {
        quant::quantize_file(&src, &dir.join(Variant::Q(bits).file()), &|_| bits, None).unwrap();
    }
    let size = |v: Variant| load(&dir, v).bytes_per_token();
    let (q4, mix, q8) = (size(Variant::Q(Bits::Q4)), size(Variant::Mix), size(Variant::Q(Bits::Q8)));
    assert!(q4 < mix && mix < q8, "mixed size {mix} should lie between {q4} and {q8}");

    // The mixed file must compute what its stored values say, matrix by matrix.
    let stored: Vec<Tensor> = original
        .iter()
        .map(|(n, shape, w)| {
            let mut back = w.clone();
            if shape.len() == 2 {
                let (q, s) = quant::quantize(w, bits_for(n), None);
                quant::dequantize_row(&q, &s, bits_for(n), &mut back);
            }
            (n.clone(), shape.clone(), back)
        })
        .collect();
    let (mixed, plain) = (load(&dir, Variant::Mix), load(&write_model("mix-stored", &stored), Variant::F32));
    let diff = max_diff(&feed(&mixed, &mut Session::new(&mixed, 16), &IDS), &feed(&plain, &mut Session::new(&plain, 16), &IDS));
    assert!(diff < 1e-4, "mixed path differs from f32 on the same values by {diff}");
}

#[test]
fn drift_helpers_measure_zero_for_identical_logits() {
    let dir = write_model("drift", &tensors());
    let model = load(&dir, Variant::F32);
    let ids: Vec<u32> = (0..300).map(|i| (i * 13 % VOCAB) as u32).collect(); // more than one pass
    let logits = super::all_logits(&model, &ids).unwrap();
    assert_eq!(logits.len(), ids.len() * VOCAB);
    let (kl, agree) = super::compare(&logits, &logits, VOCAB);
    assert!(kl.abs() < 1e-12 && agree == ids.len());
    let shifted: Vec<f32> = logits.iter().enumerate().map(|(i, v)| v + (i % 7) as f32 * 0.3).collect();
    assert!(super::compare(&logits, &shifted, VOCAB).0 > 1e-4, "different logits must show drift");
}

/// Models with random weights made by tools/make_tiny_models.py, with logits
/// from Hugging Face transformers. Unlike the made-up model above, these
/// prove the arithmetic is right, for real architectures, with no download.
/// Tests that hold the CPU kernels to bit-for-bit results do not apply when
/// a GPU does the work (`DINO_DEVICE=gpu`): there the same products run in
/// f32 and differ in rounding order. `gpu_token_steps_match_the_cpu` checks
/// the GPU instead.
fn cpu_only(name: &str) -> bool {
    let gpu = crate::device::has_gpu();
    if gpu {
        println!("{name}: holds the CPU kernels bit for bit; skipped with a GPU in use");
    }
    gpu
}

/// With a GPU in use, token steps run there; recording calibration forces
/// the CPU path (and is shown elsewhere not to change results), so the two
/// can be compared in one process. Without a GPU this compares the CPU with
/// itself and passes trivially.
#[test]
fn gpu_token_steps_match_the_cpu() {
    let compare = |name: &str, model: &Model| {
        let mut gpu = Session::new(model, 16);
        let mut cpu = Session::new(model, 16);
        cpu.calib = Some(crate::model::Calib::new(&model.cfg));
        let (a, b) = (feed(model, &mut gpu, &IDS), feed(model, &mut cpu, &IDS));
        let diff = max_diff(&a, &b);
        assert!(diff < 1e-3, "{name}: GPU and CPU token steps differ by {diff}");
        // The caches agree too: one more token after the comparison.
        let (x, y) = (feed(model, &mut gpu, &IDS[..1]), feed(model, &mut cpu, &IDS[..1]));
        assert!(max_diff(&x, &y) < 1e-3, "{name}: caches left behind differ");
    };
    for name in ["tiny-llama32", "tiny-qwen3", "tiny-qwen2", "tiny-phi3"] {
        compare(name, &load(&fixture(name), Variant::F32));
    }
    let dir = write_model("gpu-q3", &tensors());
    let variant = Variant::Q(Bits::Q3);
    super::quantize_quiet(&dir, variant, &[]).unwrap();
    compare("llama q3", &load(&dir, variant));
}

#[test]
fn cuda_decode_reuses_cache_across_logit_sizes_and_cpu_prefill() {
    if !crate::device::has_gpu() {
        return;
    }
    let dir = write_model("gpu-cache-transitions", &tensors());
    let variant = Variant::Q(Bits::Q4);
    super::quantize_quiet(&dir, variant, &[]).unwrap();
    let model = load(&dir, variant);
    model.set_prompt_chunk(8);
    let mut gpu = Session::new(&model, 16);
    let mut cpu = Session::new(&model, 16);
    cpu.calib = Some(crate::model::Calib::new(&model.cfg));
    let rows: Vec<_> = IDS.iter().map(|&id| {
        let mut row = [0.0; D];
        model.embed_row(id, &mut row).unwrap();
        row
    }).collect();
    let mut partial = [0.0; 5];
    let mut full = [0.0; VOCAB];
    let mut reference = [0.0; VOCAB];
    gpu.step(&rows[0], Some(&mut partial)).unwrap();
    cpu.step(&rows[0], Some(&mut reference)).unwrap();
    let check = |got: &[f32], want: &[f32]| {
        assert!(got.iter().all(|v| v.is_finite()), "CUDA logits contain a non-finite value");
        let diff = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(diff < 1e-3, "CUDA and CPU logits differ by {diff}");
    };
    check(&partial, &reference[..partial.len()]);
    gpu.step(&rows[1], Some(&mut full)).unwrap();
    cpu.step(&rows[1], Some(&mut reference)).unwrap();
    check(&full, &reference);

    // Overwrite a suffix on the CPU, then feed it back to the GPU cache.
    gpu.truncate(1);
    cpu.truncate(1);
    gpu.prefill(rows[2..4].as_flattened(), None).unwrap();
    cpu.prefill(rows[2..4].as_flattened(), None).unwrap();
    gpu.step(&rows[4], Some(&mut full)).unwrap();
    cpu.step(&rows[4], Some(&mut reference)).unwrap();
    check(&full, &reference);

    let path = dir.join("test.cache");
    gpu.save(&path).unwrap();
    gpu.step(&rows[5], None).unwrap();
    gpu.load(&path).unwrap();
    gpu.step(&rows[6], Some(&mut full)).unwrap();
    cpu.step(&rows[6], Some(&mut reference)).unwrap();
    check(&full, &reference);
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

#[test]
fn qwen3_dense_matches_hugging_face() {
    assert!(super::check(&fixture("tiny-qwen3"), Variant::F32, 64).unwrap());
}

#[test]
fn qwen3_mixture_of_experts_matches_hugging_face() {
    let dir = fixture("tiny-qwen3-moe");
    assert!(super::check(&dir, Variant::F32, 64).unwrap());
    let model = load(&dir, Variant::F32);
    assert_eq!((model.cfg.num_experts, model.cfg.num_experts_per_tok), (8, 2));
    // Two of eight experts run per token, so a token reads far less than the file holds.
    let file = std::fs::metadata(dir.join("model.safetensors")).unwrap().len() as usize;
    assert!(model.bytes_per_token() < file * 2 / 3, "{} of {file} bytes read per token", model.bytes_per_token());
}

#[test]
fn quantized_expert_model_computes_its_stored_values() {
    let source = fixture("tiny-qwen3-moe");
    let dir = std::env::temp_dir().join(format!("dino-test-{}-moe-quant", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for file in ["config.json", "model.safetensors"] {
        std::fs::copy(source.join(file), dir.join(file)).unwrap();
    }
    let original = crate::weights::Weights::open(&dir.join("model.safetensors")).unwrap();
    let full = load(&dir, Variant::F32);
    for bits in [Bits::Q8, Bits::Q4] {
        let variant = Variant::Q(bits);
        super::quantize_quiet(&dir, variant, &[]).unwrap();

        // A full-precision copy holding exactly what the quantizer stored.
        // Routers are always kept at 8 bits.
        let stored: Vec<Tensor> = original
            .shapes()
            .into_iter()
            .map(|(name, shape)| {
                let mut w = original.f32(&name, &shape).unwrap();
                if shape.len() == 2 && shape[1] % 32 == 0 {
                    let bits = if name.ends_with("mlp.gate.weight") { Bits::Q8 } else { bits };
                    let (q, s) = quant::quantize(&w.clone(), bits, None);
                    quant::dequantize_row(&q, &s, bits, &mut w);
                }
                (name, shape, w)
            })
            .collect();
        let stored_dir = dir.join(format!("stored-{bits:?}"));
        std::fs::create_dir_all(&stored_dir).unwrap();
        std::fs::copy(dir.join("config.json"), stored_dir.join("config.json")).unwrap();
        crate::weights::write_f32(&stored_dir.join("model.safetensors"), &stored).unwrap();

        let (quantized, plain) = (load(&dir, variant), load(&stored_dir, Variant::F32));
        let got = feed_ids(&quantized, &IDS);
        let diff = max_diff(&got, &feed_ids(&plain, &IDS));
        assert!(diff < 1e-4, "{bits:?}: quantized expert model differs from f32 on the same values by {diff}");
        assert!(quantized.bytes_per_token() * 3 < full.bytes_per_token(), "{bits:?}: quantized weights should be much smaller");
        quantized.set_fast(true);
        assert!(max_diff(&feed_ids(&quantized, &IDS), &got) < 0.05, "{bits:?}: fast kernels should stay close to exact");
    }
}

/// A copy of a fixture in a temporary folder, with `edit` applied to its config.
fn fixture_copy(name: &str, label: &str, edit: impl FnOnce(&mut serde_json::Value)) -> PathBuf {
    let source = fixture(name);
    let dir = std::env::temp_dir().join(format!("dino-test-{}-{label}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("reference")).unwrap();
    std::fs::copy(source.join("model.safetensors"), dir.join("model.safetensors")).unwrap();
    for file in std::fs::read_dir(source.join("reference")).unwrap() {
        let file = file.unwrap();
        std::fs::copy(file.path(), dir.join("reference").join(file.file_name())).unwrap();
    }
    let mut config: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(source.join("config.json")).unwrap()).unwrap();
    edit(&mut config);
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    dir
}

/// The message `Model::load` refuses a folder with.
fn load_error(dir: &Path) -> String {
    Model::load(dir, Variant::F32).err().expect("this config should be refused")
}

/// Whether a fixture still matches its reference with one config value
/// changed. It should not: that shows the fixture exercises the setting.
fn matches_with(name: &str, key: &str, value: serde_json::Value) -> bool {
    super::check(&fixture_copy(name, &format!("{name}-{key}"), |c| c[key] = value), Variant::F32, 64).unwrap()
}

/// Quantize a copy of a fixture at 8 and at 4 bits. The exact kernels must
/// compute what the stored values say, and reading a prompt layer by layer
/// must equal reading it token by token on the fast kernels too.
fn assert_quantized_fixture_computes_its_stored_values(name: &str) {
    let dir = fixture_copy(name, &format!("{name}-quant"), |_| {});
    let original = crate::weights::Weights::open(&dir.join("model.safetensors")).unwrap();
    let full = load(&dir, Variant::F32);
    for bits in [Bits::Q8, Bits::Q4] {
        let variant = Variant::Q(bits);
        super::quantize_quiet(&dir, variant, &[]).unwrap();

        // A full-precision copy holding exactly what the quantizer stored.
        let stored: Vec<Tensor> = original
            .shapes()
            .into_iter()
            .map(|(name, shape)| {
                let mut w = original.f32(&name, &shape).unwrap();
                if shape.len() == 2 {
                    assert_eq!(shape[1] % 32, 0, "{name} would be left unquantized");
                    let (q, s) = quant::quantize(&w.clone(), bits, None);
                    quant::dequantize_row(&q, &s, bits, &mut w);
                }
                (name, shape, w)
            })
            .collect();
        let stored_dir = dir.join(format!("stored-{bits:?}"));
        std::fs::create_dir_all(&stored_dir).unwrap();
        std::fs::copy(dir.join("config.json"), stored_dir.join("config.json")).unwrap();
        crate::weights::write_f32(&stored_dir.join("model.safetensors"), &stored).unwrap();

        let (quantized, plain) = (load(&dir, variant), load(&stored_dir, Variant::F32));
        let got = feed_ids(&quantized, &IDS);
        let diff = max_diff(&got, &feed_ids(&plain, &IDS));
        assert!(diff < 1e-4, "{name} {bits:?}: quantized model differs from f32 on the same values by {diff}");
        assert!(max_diff(&got, &feed_ids(&full, &IDS)) > diff, "{name} {bits:?}: quantizing should change the logits a little");
        assert!(quantized.bytes_per_token() * 3 < full.bytes_per_token(), "{name} {bits:?}: quantized weights should be much smaller");
        assert_prefill_equals_step(&quantized, &format!("{name} {bits:?} exact kernels"));
        quantized.set_fast(true);
        quantized.set_small_cache(true);
        assert_prefill_equals_step(&quantized, &format!("{name} {bits:?} fast kernels, 8-bit cache"));
    }
}

#[test]
fn phi_matches_hugging_face() {
    // Phi-3-mini's layout: fused projections, and a sliding window shorter
    // than the prompts.
    assert!(super::check(&fixture("tiny-phi3"), Variant::F32, 64).unwrap());
    // Phi-4-mini's: fewer key/value heads, tied output, part of each head
    // rotated, long-context rotation settings.
    assert!(super::check(&fixture("tiny-phi4"), Variant::F32, 64).unwrap());
    assert!(load(&fixture("tiny-phi4"), Variant::F32).tied_head());

    // The same settings as newer transformers writes them, nested under
    // rope_parameters, give the same model.
    let newer = fixture_copy("tiny-phi4", "phi4-newer", |c| {
        let mut rope = c["rope_scaling"].take();
        rope["rope_type"] = rope["type"].take();
        for key in ["rope_theta", "partial_rotary_factor", "original_max_position_embeddings"] {
            rope[key] = c[key].take();
        }
        c["rope_parameters"] = rope;
    });
    assert!(super::check(&newer, Variant::F32, 64).unwrap());

    // The fixtures are sensitive to the settings special to Phi.
    assert!(!matches_with("tiny-phi3", "sliding_window", serde_json::Value::Null));
    let plain = serde_json::json!({"type": "longrope", "short_factor": [1, 1, 1, 1, 1, 1], "long_factor": [1, 1, 1, 1, 1, 1]});
    assert!(!matches_with("tiny-phi4", "rope_scaling", plain));
    assert!(!matches_with("tiny-phi4", "max_position_embeddings", 64.into()));

    // Past the length the model was first trained for, the reference changes
    // the rotation of every position. That is not computed, so the session
    // is full there instead of going wrong.
    let model = load(&fixture("tiny-phi4"), Variant::F32);
    let mut session = Session::new(&model, 100);
    let mut row = vec![0f32; model.cfg.hidden_size];
    model.embed_row(5, &mut row).unwrap();
    (0..64).for_each(|_| session.step(&row, None).unwrap());
    assert!(session.step(&row, None).is_err());

    // Other kinds of position scaling are refused by name.
    let odd = fixture_copy("tiny-phi4", "phi4-odd", |c| c["rope_scaling"]["type"] = "linear".into());
    assert!(load_error(&odd).contains("rope_scaling.type"), "{}", load_error(&odd));
    let short = fixture_copy("tiny-phi4", "phi4-short", |c| c["rope_scaling"]["short_factor"] = serde_json::json!([1.0, 1.0]));
    assert!(load_error(&short).contains("rope_scaling.short_factor"), "{}", load_error(&short));
}

#[test]
fn quantized_phi_computes_its_stored_values() {
    if cpu_only("quantized_phi_computes_its_stored_values") {
        return;
    }
    assert_quantized_fixture_computes_its_stored_values("tiny-phi3");
    assert_quantized_fixture_computes_its_stored_values("tiny-phi4");

    // Calibration names its records after the tensors the file holds, here
    // the fused ones, or the quantizer would not find them.
    let dir = fixture("tiny-phi3");
    let model = load(&dir, Variant::F32);
    let shapes = crate::weights::Weights::open(&dir.join("model.safetensors")).unwrap().shapes();
    let importance = super::calibrate(&model, &IDS, 16).unwrap().tensors(&model);
    assert_eq!(importance.len(), shapes.iter().filter(|s| s.1.len() == 2 && !s.0.contains("embed_tokens")).count());
    for (name, shape, _) in importance {
        let stored = shapes.iter().find(|s| s.0 == name).unwrap_or_else(|| panic!("no tensor named {name}"));
        assert_eq!(shape, stored.1[1..], "{name}");
    }
}

#[test]
fn gemma3_text_matches_hugging_face() {
    // Windowed and full layers with their own rotation bases, norms on both
    // sides of each half layer, scaled embeddings and attention, GELU, and
    // squashed logits.
    assert!(super::check(&fixture("tiny-gemma3"), Variant::F32, 64).unwrap());

    // The same model as older configs on the Hub describe it.
    let older = fixture_copy("tiny-gemma3", "gemma3-older", |c| {
        let c = c.as_object_mut().unwrap();
        c.remove("layer_types");
        c.remove("rope_parameters");
        c.extend([("rope_theta".to_string(), 1e6.into()), ("rope_local_base_freq".to_string(), 1e4.into()), ("sliding_window_pattern".to_string(), 2.into())]);
    });
    assert!(super::check(&older, Variant::F32, 64).unwrap());

    // The fixture is sensitive to the settings special to Gemma.
    assert!(!matches_with("tiny-gemma3", "sliding_window", 64.into()));
    assert!(!matches_with("tiny-gemma3", "query_pre_attn_scalar", 32.into()));
    assert!(!matches_with("tiny-gemma3", "final_logit_softcapping", serde_json::Value::Null));
    assert!(!matches_with("tiny-gemma3", "layer_types", serde_json::json!(["full_attention", "sliding_attention", "sliding_attention", "full_attention"])));
    assert!(!matches_with("tiny-gemma3", "rope_parameters", serde_json::json!({"full_attention": {"rope_theta": 1e4}, "sliding_attention": {"rope_theta": 1e4}})));

    // Settings that are not computed are refused by name.
    for (key, value) in [
        ("attn_logit_softcapping", serde_json::json!(50.0)),
        ("use_bidirectional_attention", true.into()),
        ("attention_bias", true.into()),
        ("hidden_activation", "gelu".into()),
        ("rope_scaling", serde_json::json!({"rope_type": "linear", "factor": 8.0})),
        ("sliding_window", serde_json::Value::Null),
        ("layer_types", serde_json::json!(["chunked_attention"])),
    ] {
        let error = load_error(&fixture_copy("tiny-gemma3", &format!("gemma3-refused-{key}"), |c| c[key] = value));
        assert!(error.contains(key), "{key}: {error}");
    }
}

#[test]
fn quantized_gemma3_computes_its_stored_values() {
    assert_quantized_fixture_computes_its_stored_values("tiny-gemma3");
}

/// The tests below refuse settings by name; `key` is the config key to set
/// and `named` what the error must mention.
fn assert_refused(name: &str, key: &str, value: serde_json::Value, named: &str) {
    let error = load_error(&fixture_copy(name, &format!("{name}-refused-{key}"), |c| c[key] = value.clone()));
    assert!(error.contains(named), "{name} with {key} = {value}: {error}");
}

#[test]
fn qwen2_matches_hugging_face() {
    // Biases on queries, keys and values, and a window of 4 on layers 1 and 2.
    assert!(super::check(&fixture("tiny-qwen2"), Variant::F32, 64).unwrap());

    // The fixture is sensitive to the biases: with them zeroed it no longer matches.
    let dir = fixture_copy("tiny-qwen2", "qwen2-no-bias", |_| {});
    let original = crate::weights::Weights::open(&fixture("tiny-qwen2").join("model.safetensors")).unwrap();
    let mut biases = 0;
    let zeroed: Vec<Tensor> = original
        .shapes()
        .into_iter()
        .map(|(name, shape)| {
            let mut w = original.f32(&name, &shape).unwrap();
            if name.ends_with("_proj.bias") {
                assert!(w.iter().all(|v| v.abs() > 0.5), "{name} should be far from zero");
                w.fill(0.0);
                biases += 1;
            }
            (name, shape, w)
        })
        .collect();
    assert_eq!(biases, 9, "three biases in each of three layers");
    crate::weights::write_f32(&dir.join("model.safetensors"), &zeroed).unwrap();
    assert!(!super::check(&dir, Variant::F32, 64).unwrap());

    // And to each of the three window settings; the same layers listed by
    // type, as newer configs do, are the same model.
    assert!(!matches_with("tiny-qwen2", "use_sliding_window", false.into()));
    assert!(!matches_with("tiny-qwen2", "sliding_window", 6.into()));
    assert!(!matches_with("tiny-qwen2", "max_window_layers", 2.into()));
    assert!(matches_with("tiny-qwen2", "layer_types", serde_json::json!(["full_attention", "sliding_attention", "sliding_attention"])));
    assert!(!matches_with("tiny-qwen2", "layer_types", serde_json::json!(["sliding_attention", "sliding_attention", "full_attention"])));

    // Settings that are not computed are refused by name.
    assert_refused("tiny-qwen2", "sliding_window", 0.into(), "sliding_window");
    assert_refused("tiny-qwen2", "layer_types", serde_json::json!(["full_attention", "chunked_attention", "full_attention"]), "layer_types");
    assert_refused("tiny-qwen2", "hidden_act", "gelu".into(), "hidden_act");
    assert_refused("tiny-qwen2", "rope_scaling", serde_json::json!({"type": "yarn", "factor": 4.0}), "rope_type");
    // Layers listed as windowed while the window is switched off.
    let off = fixture_copy("tiny-qwen2", "qwen2-off", |c| {
        c["use_sliding_window"] = false.into();
        c["layer_types"] = serde_json::json!(["full_attention", "sliding_attention", "sliding_attention"]);
    });
    assert!(load_error(&off).contains("layer_types"), "{}", load_error(&off));
    // Qwen3 has the same window settings; there they are not checked, so refused.
    assert_refused("tiny-qwen3", "use_sliding_window", true.into(), "use_sliding_window");
    assert_refused("tiny-qwen3", "attention_bias", true.into(), "attention_bias");
}

#[test]
fn mistral_matches_hugging_face() {
    // A window of 5 on every layer.
    assert!(super::check(&fixture("tiny-mistral"), Variant::F32, 64).unwrap());
    assert!(!matches_with("tiny-mistral", "sliding_window", serde_json::Value::Null));
    assert!(!matches_with("tiny-mistral", "sliding_window", 4.into()));
    // A config that does not say gets the reference's 4096, not this window.
    let unsaid = fixture_copy("tiny-mistral", "mistral-unsaid", |c| drop(c.as_object_mut().unwrap().remove("sliding_window")));
    assert!(!super::check(&unsaid, Variant::F32, 64).unwrap());

    assert_refused("tiny-mistral", "sliding_window", 0.into(), "sliding_window");
    assert_refused("tiny-mistral", "hidden_act", "gelu".into(), "hidden_act");
    // Llama 3's rotation is checked for Llama only.
    let llama3 = serde_json::json!({"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 64});
    assert_refused("tiny-mistral", "rope_scaling", llama3, "rope_type");
}

#[test]
fn llama_3_2_matches_hugging_face() {
    // A head size named in the config, a tied output, and Llama 3's rotation
    // with speeds in each of its three ranges.
    let dir = fixture("tiny-llama32");
    assert!(super::check(&dir, Variant::F32, 64).unwrap());
    let model = load(&dir, Variant::F32);
    assert!(model.tied_head());
    assert_eq!(model.cfg.head_dim() * model.cfg.num_attention_heads, 2 * model.cfg.hidden_size, "the head size is not hidden / heads here");

    // The same settings as newer transformers writes them.
    let newer = fixture_copy("tiny-llama32", "llama32-newer", |c| {
        let mut rope = c["rope_scaling"].take();
        rope["rope_theta"] = c["rope_theta"].take();
        c["rope_parameters"] = rope;
    });
    assert!(super::check(&newer, Variant::F32, 64).unwrap());
    // Without an original length the model's full length stands in, as in the reference.
    let fallback = fixture_copy("tiny-llama32", "llama32-fallback", |c| {
        c["rope_scaling"].as_object_mut().unwrap().remove("original_max_position_embeddings");
        c["max_position_embeddings"] = 64.into();
    });
    assert!(super::check(&fallback, Variant::F32, 64).unwrap());

    // The fixture is sensitive to each rotation setting.
    assert!(!matches_with("tiny-llama32", "rope_scaling", serde_json::Value::Null));
    assert!(!matches_with("tiny-llama32", "rope_theta", 10000.0.into()));
    for (key, value) in [("factor", 8.0), ("low_freq_factor", 2.0), ("high_freq_factor", 8.0), ("original_max_position_embeddings", 128.0)] {
        let changed = fixture_copy("tiny-llama32", &format!("llama32-{key}"), |c| c["rope_scaling"][key] = value.into());
        assert!(!super::check(&changed, Variant::F32, 64).unwrap(), "{key}");
    }

    // Settings that are not computed are refused by name.
    assert_refused("tiny-llama32", "attention_bias", true.into(), "attention_bias");
    assert_refused("tiny-llama32", "mlp_bias", true.into(), "mlp_bias");
    assert_refused("tiny-llama32", "hidden_act", "relu".into(), "hidden_act");
    assert_refused("tiny-llama32", "rope_scaling", serde_json::json!({"rope_type": "linear", "factor": 2.0}), "rope_type");
    assert_refused("tiny-llama32", "rope_scaling", serde_json::json!({"rope_type": "llama3", "low_freq_factor": 1.0, "high_freq_factor": 4.0}), "rope_scaling.factor");
}

#[test]
fn smollm3_matches_hugging_face() {
    // Layers 0 and 2 rotate queries and keys, layers 1 and 3 do not.
    assert!(super::check(&fixture("tiny-smollm3"), Variant::F32, 64).unwrap());
    assert!(load(&fixture("tiny-smollm3"), Variant::F32).tied_head());
    // The same layers listed one by one, as the real model's config does.
    assert!(matches_with("tiny-smollm3", "no_rope_layers", serde_json::json!([1, 0, 1, 0])));
    // Sensitive to which layers they are.
    assert!(!matches_with("tiny-smollm3", "no_rope_layers", serde_json::json!([1, 1, 1, 1])));
    assert!(!matches_with("tiny-smollm3", "no_rope_layers", serde_json::json!([0, 1, 0, 1])));
    assert!(!matches_with("tiny-smollm3", "no_rope_layer_interval", 4.into()));

    // Settings that are not computed are refused by name.
    assert_refused("tiny-smollm3", "use_sliding_window", true.into(), "use_sliding_window");
    assert_refused("tiny-smollm3", "layer_types", serde_json::json!(["full_attention", "sliding_attention", "full_attention", "full_attention"]), "layer_types");
    assert_refused("tiny-smollm3", "no_rope_layers", serde_json::json!([1, 0]), "no_rope_layers");
    assert_refused("tiny-smollm3", "no_rope_layers", serde_json::json!([1, "no", 1, 0]), "no_rope_layers");
    assert_refused("tiny-smollm3", "no_rope_layer_interval", 0.into(), "no_rope_layer_interval");
    assert_refused("tiny-smollm3", "attention_bias", true.into(), "attention_bias");
    assert_refused("tiny-smollm3", "mlp_bias", true.into(), "mlp_bias");
}

#[test]
fn quantized_llama_relatives_compute_their_stored_values() {
    if cpu_only("quantized_llama_relatives_compute_their_stored_values") {
        return;
    }
    for name in ["tiny-qwen2", "tiny-mistral", "tiny-llama32", "tiny-smollm3"] {
        assert_quantized_fixture_computes_its_stored_values(name);

        // Biases are not matrices, so the quantizer leaves them as they are.
        let dir = fixture_copy(name, &format!("{name}-kept"), |_| {});
        super::quantize_quiet(&dir, Variant::Q(Bits::Q4), &[]).unwrap();
        let (before, after) = (crate::weights::Weights::open(&dir.join("model.safetensors")).unwrap(), crate::weights::Weights::open(&dir.join(Variant::Q(Bits::Q4).file())).unwrap());
        let one_d: Vec<_> = before.shapes().into_iter().filter(|s| s.1.len() == 1).collect();
        assert_eq!(one_d.iter().filter(|s| s.0.ends_with(".bias")).count(), if name == "tiny-qwen2" { 9 } else { 0 }, "{name}");
        for (tensor, shape) in one_d {
            assert_eq!(after.f32(&tensor, &shape).unwrap(), before.f32(&tensor, &shape).unwrap(), "{name}: {tensor}");
        }

        // Calibration names a record for every matrix that is multiplied: all
        // of them, but for an embedding table that is only looked up.
        let model = load(&dir, Variant::F32);
        let shapes = before.shapes();
        let importance = super::calibrate(&model, &IDS, 16).unwrap().tensors(&model);
        assert_eq!(importance.len(), shapes.iter().filter(|s| s.1.len() == 2 && (model.tied_head() || !s.0.contains("embed_tokens"))).count(), "{name}");
        for (tensor, shape, _) in importance {
            let stored = shapes.iter().find(|s| s.0 == tensor).unwrap_or_else(|| panic!("{name}: no tensor named {tensor}"));
            assert_eq!(shape, stored.1[1..], "{name}: {tensor}");
        }
    }
}

/// Logits after each id, for a model of any size.
fn feed_ids(model: &Model, ids: &[u32]) -> Vec<Vec<f32>> {
    let mut session = Session::new(model, 32);
    let mut row = vec![0f32; model.cfg.hidden_size];
    ids.iter()
        .map(|&id| {
            let mut logits = vec![0f32; model.cfg.vocab_size];
            model.embed_row(id, &mut row).unwrap();
            session.step(&row, Some(&mut logits)).unwrap();
            logits
        })
        .collect()
}

#[test]
fn eight_bit_cache_stays_close_and_survives_save_and_truncate() {
    let dir = write_model("kv8", &tensors());
    let model = load(&dir, Variant::F32);
    let exact = feed(&model, &mut Session::new(&model, 16), &IDS);
    let full_bytes = model.cache_bytes_per_token();
    model.set_small_cache(true);
    assert!(model.cache_bytes_per_token() * 3 < full_bytes, "8-bit cache should be far smaller");

    let mut small = Session::new(&model, 16);
    let got = feed(&model, &mut small, &IDS);
    let (diff, size) = (max_diff(&got, &exact), exact.iter().flatten().fold(0f32, |m, v| m.max(v.abs())));
    println!("8-bit cache: max logit diff {diff:.2e} on logits up to {size:.2}");
    assert!(diff > 0.0 && diff < size * 0.05, "8-bit cache drifted {diff} on logits up to {size}");

    // Truncating and continuing gives the same result as the first run.
    small.truncate(5);
    assert_eq!(feed(&model, &mut small, &IDS[5..]), got[5..]);

    // A saved 8-bit cache comes back identical.
    small.truncate(5);
    let file = dir.join("state.kv");
    small.save(&file).unwrap();
    let mut restored = Session::new(&model, 16);
    restored.load(&file).unwrap();
    assert_eq!(feed(&model, &mut restored, &IDS[5..]), got[5..]);
}

#[test]
fn tuning_is_saved_and_used_on_the_next_load() {
    let dir = write_model("tune", &tensors());
    let cores = std::thread::available_parallelism().unwrap().get();
    assert!(super::tune(&dir, Variant::F32, true, 64, 1, None, 0.0, 0).unwrap());
    let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("tune.json")).unwrap()).unwrap();
    let threads = saved["f32"]["threads"].as_u64().unwrap() as usize;
    assert!((1..=cores).contains(&threads));
    assert!(super::tune(&dir, Variant::F32, true, 16, 1, None, 0.0, 0).is_err(), "a context too small to measure in is refused");

    // The next load uses what was measured, unless DINO_THREADS overrides it.
    if std::env::var("DINO_THREADS").is_err() {
        assert_eq!(load(&dir, Variant::F32).threads(), threads);
        // A different, deliberately odd value proves the file is what decides.
        let other = if threads == 1 { 2 } else { 1 };
        std::fs::write(dir.join("tune.json"), format!(r#"{{"f32":{{"threads":{other}}}}}"#)).unwrap();
        assert_eq!(load(&dir, Variant::F32).threads(), other);
        // Nonsense in the file is ignored.
        std::fs::write(dir.join("tune.json"), "not json").unwrap();
        assert_eq!(load(&dir, Variant::F32).threads(), crate::pool::fast_cores());
    }
}

#[test]
fn reading_experts_ahead_changes_nothing_but_timing() {
    let dir = std::env::temp_dir().join(format!("dino-test-{}-ahead", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let shape = crate::synth::Shape { hidden: 64, intermediate: 128, layers: 3, heads: 4, kv_heads: 2, vocab: 96, experts: 8, top_k: 2, expert_inner: 64 };
    crate::synth::write(&dir, &shape).unwrap();
    super::quantize_quiet(&dir, Variant::Q(Bits::Q8), &[]).unwrap();

    let model = load(&dir, Variant::Q(Bits::Q8));
    assert!(!model.expert_streaming(), "a tiny file should not switch reading ahead on by itself");
    let plain = feed_ids(&model, &IDS);
    assert_eq!(model.lookahead_stats(), (0, 0));

    model.set_expert_streaming(true);
    assert_eq!(feed_ids(&model, &IDS), plain, "reading ahead must not change any logit");
    // Every token guesses 2 experts for each layer that has an expert layer after it: 2 of the 3.
    let (guesses, hits) = model.lookahead_stats();
    assert_eq!(guesses, IDS.len() * 2 * 2);
    assert!(hits <= guesses);

    // Weights loaded into memory as f32 have nothing to read ahead; still correct.
    let full = load(&dir, Variant::F32);
    let want = feed_ids(&full, &IDS);
    full.set_expert_streaming(true);
    assert_eq!(feed_ids(&full, &IDS), want);

    assert!(crate::pool::physical_memory().is_some_and(|bytes| bytes > 1 << 30), "physical memory should be readable here");
}

/// Reading a prompt layer by layer must give exactly what reading it token
/// by token gives, and leave the session able to continue the same way.
fn assert_prefill_equals_step(model: &Model, label: &str) {
    let (d, vocab) = (model.cfg.hidden_size, model.cfg.vocab_size);
    let stepped = feed_ids(model, &IDS);
    let mut rows = vec![0f32; 7 * d];
    rows.chunks_exact_mut(d).zip(&IDS).for_each(|(row, &id)| model.embed_row(id, row).unwrap());
    for chunk in [2, 3, 32] {
        model.set_prompt_chunk(chunk);
        let mut session = Session::new(model, 32);
        let mut logits = vec![0f32; vocab];
        session.prefill(&rows, Some(&mut logits)).unwrap();
        assert_eq!(session.pos(), 7, "{label}, chunk {chunk}");
        assert_eq!(logits, stepped[6], "{label}, chunk {chunk}: logits after the prompt differ");
        let mut row = vec![0f32; d];
        model.embed_row(IDS[7], &mut row).unwrap();
        session.step(&row, Some(&mut logits)).unwrap();
        assert_eq!(logits, stepped[7], "{label}, chunk {chunk}: the next token differs, so the cache differs");
    }
    // A prompt that does not fit is refused before anything changes.
    let mut small = Session::new(model, 4);
    assert!(small.prefill(&rows, None).is_err());
    assert_eq!(small.pos(), 0);
}

#[test]
fn layer_by_layer_prompt_reading_matches_token_by_token() {
    if cpu_only("layer_by_layer_prompt_reading_matches_token_by_token") {
        return;
    }
    // Full precision.
    let dir = write_model("prefill", &tensors());
    assert_prefill_equals_step(&load(&dir, Variant::F32), "f32");

    // Quantized, with the integer kernels and the 8-bit cache.
    quant::quantize_file(&dir.join("model.safetensors"), &dir.join(Variant::Q(Bits::Q4).file()), &|_| Bits::Q4, None).unwrap();
    let quantized = load(&dir, Variant::Q(Bits::Q4));
    assert_prefill_equals_step(&quantized, "q4 exact kernels");
    quantized.set_fast(true);
    quantized.set_small_cache(true);
    assert_prefill_equals_step(&quantized, "q4 fast kernels, 8-bit cache");
    quantized.set_kernel(quant::Kernel::Fast8);
    assert_prefill_equals_step(&quantized, "q4 fast kernels with 8-bit inputs");

    // What `dino tune` recorded decides which fast kernel a load uses.
    std::fs::write(dir.join("tune.json"), r#"{"q4":{"kernel":"fast8"}}"#).unwrap();
    let tuned = load(&dir, Variant::Q(Bits::Q4));
    tuned.set_fast(true);
    assert_eq!(tuned.kernel(), quant::Kernel::Fast8);
    tuned.set_fast(false);
    assert_eq!(tuned.kernel(), quant::Kernel::Exact);
    quantized.set_fast(true);
    assert_eq!(quantized.kernel(), quant::Kernel::Fast, "a model loaded before tuning keeps the accurate kernel");

    // Qwen3 with a mix of dense and expert layers and its head norms.
    assert_prefill_equals_step(&load(&fixture("tiny-qwen3-moe"), Variant::F32), "qwen3 experts");

    // Phi's fused matrices, its window, and Phi-4-mini's partly rotated heads.
    assert_prefill_equals_step(&load(&fixture("tiny-phi3"), Variant::F32), "phi3");
    assert_prefill_equals_step(&load(&fixture("tiny-phi4"), Variant::F32), "phi4");

    // Gemma 3: a window shorter than the prompt, two rotation bases, norms
    // after attention and feed-forward.
    assert_prefill_equals_step(&load(&fixture("tiny-gemma3"), Variant::F32), "gemma3");

    // Qwen2's biases and late window, Mistral's window, Llama 3's rotation
    // with a named head size, SmolLM3's layers without rotation.
    for name in ["tiny-qwen2", "tiny-mistral", "tiny-llama32", "tiny-smollm3"] {
        assert_prefill_equals_step(&load(&fixture(name), Variant::F32), name);
    }

    // Experts in every layer, quantized, read ahead, on several threads.
    let moe = std::env::temp_dir().join(format!("dino-test-{}-prefill-moe", std::process::id()));
    let _ = std::fs::remove_dir_all(&moe);
    let shape = crate::synth::Shape { hidden: 64, intermediate: 128, layers: 3, heads: 4, kv_heads: 2, vocab: 96, experts: 8, top_k: 2, expert_inner: 64 };
    crate::synth::write(&moe, &shape).unwrap();
    super::quantize_quiet(&moe, Variant::Q(Bits::Q8), &[]).unwrap();
    let mut experts = load(&moe, Variant::Q(Bits::Q8));
    experts.set_threads(3);
    experts.par_min = 0;
    experts.set_fast(true);
    experts.set_expert_streaming(true);
    assert_prefill_equals_step(&experts, "experts, read ahead, threads");
}

#[test]
fn cache_folder_stays_under_its_limit() {
    let dir = std::env::temp_dir().join(format!("dino-test-{}-prune", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = |i: u64, ext: &str| dir.join(format!("{i:016x}.{ext}"));
    // Five files of 1000 bytes, written oldest first with distinct times.
    for i in 0..5u64 {
        let path = file(i, if i % 2 == 0 { "kv" } else { "img" });
        std::fs::write(&path, vec![0u8; 1000]).unwrap();
        let when = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000 + i);
        std::fs::File::options().write(true).open(&path).unwrap().set_modified(when).unwrap();
    }
    // Files that are not the engine's are never counted or touched.
    std::fs::write(dir.join("notes.txt"), vec![0u8; 5000]).unwrap();
    std::fs::write(dir.join("short.kv"), vec![0u8; 5000]).unwrap();

    crate::engine::prune_cache(&dir, 2500);
    let left = |i: u64, ext: &str| file(i, ext).exists();
    assert!(!left(0, "kv") && !left(1, "img") && !left(2, "kv"), "the three oldest should be gone");
    assert!(left(3, "img") && left(4, "kv"), "the two newest fit the limit and stay");
    assert!(dir.join("notes.txt").exists() && dir.join("short.kv").exists(), "other files are left alone");

    // Even a limit of zero keeps the newest file: something was just written for a reason.
    crate::engine::prune_cache(&dir, 0);
    assert!(!left(3, "img") && left(4, "kv"));
    crate::engine::prune_cache(&dir.join("missing"), 0); // a missing folder is not an error
}

#[test]
fn only_plain_model_names_reach_a_url_or_a_folder() {
    assert_eq!(super::model_url("HuggingFaceTB/SmolLM2-135M", "config.json").unwrap(), "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/config.json");
    for bad in ["SmolLM2", "a/b/c", "../etc", "a/..", "a/.hidden", "/b", "a/", "a b/c", "a/b?x=1", "a/b#c", "a/b%2e", "-o/x\ny"] {
        assert!(super::model_url(bad, "config.json").is_err(), "{bad:?} should be refused");
    }
    assert_eq!(super::hub_token(None).unwrap(), None);
    assert_eq!(super::hub_token(Some("  ".into())).unwrap(), None);
    assert_eq!(super::hub_token(Some(" hf_Abc-123\n".into())).unwrap().as_deref(), Some("hf_Abc-123"));
    for bad in ["hf_a\"\nurl = \"http://x", "a b", "a\\b", "tok\ren"] {
        assert!(super::hub_token(Some(bad.into())).is_err(), "{bad:?}");
    }
    // A refused name fails before any folder is made or program is run.
    let into = std::env::temp_dir().join(format!("dino-test-{}-pull", std::process::id()));
    assert!(super::pull("../x", &into, Some(Variant::F32), None).is_err());
    assert!(!into.exists());
}

#[test]
fn split_weight_files_join_into_the_same_model() {
    // One model written whole, and the same tensors split over two files.
    let all = tensors();
    let whole = write_model("merge-whole", &all);
    let split = write_model("merge-split", &all[..all.len() / 2]);
    let second = write_model("merge-second", &all[all.len() / 2..]);
    let parts = [split.join("model.safetensors"), second.join("model.safetensors")];
    let joined = split.join("joined.safetensors");
    crate::weights::merge_picking(&parts, &joined, &|_, _| true).unwrap();
    let (a, b) = (crate::weights::Weights::open(&whole.join("model.safetensors")).unwrap(), crate::weights::Weights::open(&joined).unwrap());
    assert_eq!(a.shapes(), b.shapes());
    for (name, shape) in a.shapes() {
        assert_eq!(a.f32(&name, &shape).unwrap(), b.f32(&name, &shape).unwrap(), "{name}");
    }
    // The same tensor in two files is an error, not a silent overwrite.
    assert!(crate::weights::merge_picking(&[parts[0].clone(), parts[0].clone()], &joined, &|_, _| true).is_err());
    // Consuming: same result, and the parts are gone.
    let eaten = split.join("eaten.safetensors");
    crate::weights::merge_consuming(&parts, &eaten).unwrap();
    assert!(parts.iter().all(|p| !p.exists()));
    assert_eq!(std::fs::read(&joined).unwrap(), std::fs::read(&eaten).unwrap());

    let index = r#"{"weight_map":{"a":"model-00002-of-00002.safetensors","b":"model-00001-of-00002.safetensors","c":"model-00001-of-00002.safetensors"}}"#;
    assert_eq!(super::shard_names(index, "model").unwrap(), ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]);
    for bad in [r#"{"weight_map":{"a":"../../x.safetensors"}}"#, r#"{"weight_map":{"a":"model-1/../x.safetensors"}}"#, r#"{"weight_map":{}}"#, r#"{"weight_map":{"a":7}}"#, "nope"] {
        assert!(super::shard_names(bad, "model").is_err(), "{bad}");
    }
}

#[test]
fn whole_engine_answers_through_the_server_code() {
    use crate::engine::{Engine, Options};
    use crate::server::Job;
    let dir = write_model("engine", &tensors());
    crate::synth::write_tokenizer(&dir, VOCAB).unwrap();
    quant::quantize_file(&dir.join("model.safetensors"), &dir.join(Variant::Q(Bits::Q4).file()), &|_| Bits::Q4, None).unwrap();
    let mut engine = Engine::load(&dir, "q4", 128, false).unwrap();
    assert!(engine.has_chat_template());
    let options = Options { max_tokens: 12, ..Options::default() };
    let messages = [crate::chat::Message::new("user", "t10 t11 t12")];

    // Pieces handed out while generating add up to the final text.
    let mut streamed = String::new();
    let reply = engine.chat(&messages, &options, &mut |piece| { streamed.push_str(piece); true }).unwrap();
    assert!(reply.generated_tokens > 0 && reply.generated_tokens <= 12);
    assert_eq!(streamed, reply.text);
    // "user t10 t11 t12 end assistant": six words, six tokens.
    assert_eq!(reply.prompt_tokens, 6);

    // The same question again gives the same answer, reusing the conversation so far.
    let again = engine.chat(&messages, &options, &mut |_| true).unwrap();
    assert_eq!(again.text, reply.text);
    assert!(again.reused_tokens > 0);

    // And through the server's request handling, as an app would ask.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let want = reply.text.clone();
    std::thread::spawn(move || {
        let mut generate = |job: &Job, options: &Options, on_text: &mut dyn FnMut(&str) -> bool| match job {
            Job::Chat(messages) => engine.chat(messages, options, on_text),
            Job::Complete(prompt) => engine.complete(prompt, options, on_text),
        };
        crate::server::serve(listener, "tiny", &Options::default(), false, &mut generate).unwrap();
    });
    use std::io::{Read, Write};
    let mut stream = std::net::TcpStream::connect(addr).unwrap();
    let body = r#"{"max_tokens":12,"messages":[{"role":"user","content":"t10 t11 t12"}]}"#;
    write!(stream, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    let mut got = String::new();
    stream.read_to_string(&mut got).unwrap();
    let json: serde_json::Value = serde_json::from_str(got.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(json["choices"][0]["message"]["content"], want.as_str(), "{got}");
    assert_eq!(json["usage"]["prompt_tokens"], 6);
}

/// On Apple devices Accelerate, elsewhere the engine's own f32 kernel, or
/// the GPU when one is in use; against reading token by token.
#[test]
fn system_matrix_library_reads_prompts_to_the_same_answer() {
    let dir = write_model("accelerate", &tensors());
    quant::quantize_file(&dir.join("model.safetensors"), &dir.join(Variant::Q(Bits::Q4).file()), &|_| Bits::Q4, None).unwrap();
    // Twelve tokens: enough inputs at once for the library to be used.
    let ids: Vec<u32> = IDS.iter().chain(&IDS[..4]).copied().collect();
    // The Gemma model has layers that only look back four tokens, and the
    // Qwen one shares each key head between query heads.
    // The others add biases after the library's product (Qwen2), a window
    // on every layer (Mistral), and layers without rotation (SmolLM3).
    let more = ["tiny-qwen2", "tiny-mistral", "tiny-llama32", "tiny-smollm3"].map(|name| (fixture(name), Variant::F32));
    for (dir, variant) in [(dir.clone(), Variant::F32), (dir.clone(), Variant::Q(Bits::Q4)), (fixture("tiny-gemma3"), Variant::F32), (fixture("tiny-qwen3"), Variant::F32)].into_iter().chain(more) {
        let model = load(&dir, variant);
        let (d, vocab) = (model.cfg.hidden_size, model.cfg.vocab_size);
        let mut rows = vec![0f32; ids.len() * d];
        rows.chunks_exact_mut(d).zip(&ids).for_each(|(row, &id)| model.embed_row(id, row).unwrap());
        let read = |accelerate: bool| {
            assert_eq!(model.set_accelerate(accelerate), accelerate);
            let mut session = Session::new(&model, 32);
            let mut logits = vec![0f32; vocab];
            if accelerate {
                session.prefill(&rows, Some(&mut logits)).unwrap();
            } else {
                // Token by token: never a many-input product, so neither
                // a library nor a GPU, whatever this machine has.
                for (i, row) in rows.chunks_exact(d).enumerate() {
                    session.step(row, if i + 1 == ids.len() { Some(&mut logits) } else { None }).unwrap();
                }
            }
            // One more token shows the cache it left behind is right too.
            let mut next = vec![0f32; vocab];
            session.step(&rows[..d], Some(&mut next)).unwrap();
            (logits, next)
        };
        // Exact arithmetic both ways, so only rounding order differs.
        let (own, library) = (read(false), read(true));
        assert_ne!(own.0, library.0, "{}: the library was not used", variant.name());
        for (a, b) in [(&own.0, &library.0), (&own.1, &library.1)] {
            let diff = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            assert!(diff < 1e-3, "{}: logits differ by {diff}", variant.name());
        }
    }
}

#[test]
fn precision_is_chosen_to_fit_the_device() {
    let gb = 1u64 << 30;
    let pick = |weights: u64, memory: u64| super::fitting(weights, Some(memory)).0;
    // 1.7B weights: 1.8 GB at 8 bits fits 8 GB; 4.5B (4.8 GB) needs 4 bits there; 8B is too big either way.
    assert_eq!(pick(1_700_000_000, 8 * gb), Variant::Q(Bits::Q8));
    assert_eq!(pick(4_500_000_000, 8 * gb), Variant::Q(Bits::Q4));
    assert_eq!(pick(4_500_000_000, 16 * gb), Variant::Q(Bits::Q8));
    let (variant, note) = super::fitting(8_000_000_000, Some(8 * gb));
    assert!(variant == Variant::Q(Bits::Q4) && note.starts_with("warning"), "{note}");
    assert_eq!(super::fitting(1, None).0, Variant::Q(Bits::Q8));
}

#[test]
fn misspelled_options_are_caught() {
    assert_eq!(super::suggest("temperature"), Some("temp"));
    assert_eq!(super::suggest("repeat_penalty"), Some("repeat-penalty"));
    assert_eq!(super::suggest("weight"), Some("weights"));
    assert_eq!(super::suggest("seeed"), Some("seed"));
    assert_eq!(super::suggest("zzzz"), None);
    let args: Vec<String> = ["run", "x", "y", "--temperature", "0.7"].iter().map(|s| s.to_string()).collect();
    assert!(super::dispatch(&args).unwrap_err().contains("--temp"));
}
