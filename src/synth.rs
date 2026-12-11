//! Make a model folder filled with made-up weights.
//!
//! The kernels take the same time whatever the numbers are, so a made-up
//! model of realistic size measures speed without any download. Its output
//! is meaningless text.

use crate::weights::Result;
use std::io::Write;
use std::path::Path;

pub struct Shape {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub vocab: usize,
    /// Experts per layer; 0 makes a dense model.
    pub experts: usize,
    /// Experts each token is sent to.
    pub top_k: usize,
    /// Inner width of one expert.
    pub expert_inner: usize,
}

/// Write a made-up tokenizer and chat template for a vocabulary of `vocab`
/// tokens, so a made-up model can be driven through chat and the server
/// like a real one. Words are split on spaces; token 0 ends a reply.
pub fn write_tokenizer(dir: &Path, vocab: usize) -> Result<()> {
    const NAMED: [&str; 4] = ["end", "user", "assistant", "system"];
    let words: serde_json::Map<String, serde_json::Value> =
        (0..vocab).map(|i| (NAMED.get(i).map_or_else(|| format!("t{i}"), |w| w.to_string()), i.into())).collect();
    let unknown = words.keys().last().cloned().unwrap_or_default();
    let tokenizer = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [], "normalizer": null,
        "pre_tokenizer": {"type": "WhitespaceSplit"}, "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "vocab": words, "unk_token": unknown},
    });
    let config = serde_json::json!({
        "eos_token": "end",
        "chat_template": "{% for m in messages %}{{ m.role }} {{ m.content }} end {% endfor %}{% if add_generation_prompt %}assistant {% endif %}",
    });
    for (file, value) in [("tokenizer.json", tokenizer), ("tokenizer_config.json", config)] {
        std::fs::write(dir.join(file), value.to_string()).map_err(|e| format!("{}: {e}", dir.join(file).display()))?;
    }
    Ok(())
}

/// Write `config.json` and a full-precision `model.safetensors` into `dir`.
pub fn write(dir: &Path, s: &Shape) -> Result<()> {
    if s.heads == 0 || s.kv_heads == 0 || s.hidden % s.heads != 0 {
        return Err("hidden must be a multiple of heads".into());
    }
    let io = |e: std::io::Error| format!("{}: {e}", dir.display());
    std::fs::create_dir_all(dir).map_err(io)?;
    let config = serde_json::json!({
        "model_type": if s.experts > 0 { "qwen3_moe" } else { "llama" },
        "hidden_size": s.hidden, "intermediate_size": s.intermediate,
        "num_hidden_layers": s.layers, "num_attention_heads": s.heads, "num_key_value_heads": s.kv_heads,
        "vocab_size": s.vocab, "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "eos_token_id": 0,
        "num_experts": s.experts, "num_experts_per_tok": s.top_k, "moe_intermediate_size": s.expert_inner,
        "norm_topk_prob": true, "decoder_sparse_step": 1,
    });
    std::fs::write(dir.join("config.json"), config.to_string()).map_err(io)?;

    let (d, m) = (s.hidden, s.intermediate);
    let kvd = d / s.heads * s.kv_heads;
    let mut tensors = vec![("model.embed_tokens.weight".to_string(), vec![s.vocab, d]), ("model.norm.weight".into(), vec![d])];
    for i in 0..s.layers {
        let mut layer = vec![
            ("input_layernorm.weight".to_string(), vec![d]),
            ("self_attn.q_proj.weight".into(), vec![d, d]),
            ("self_attn.k_proj.weight".into(), vec![kvd, d]),
            ("self_attn.v_proj.weight".into(), vec![kvd, d]),
            ("self_attn.o_proj.weight".into(), vec![d, d]),
            ("post_attention_layernorm.weight".into(), vec![d]),
        ];
        if s.experts == 0 {
            layer.extend([("mlp.gate_proj.weight".into(), vec![m, d]), ("mlp.up_proj.weight".into(), vec![m, d]), ("mlp.down_proj.weight".into(), vec![d, m])]);
        } else {
            layer.push(("mlp.gate.weight".into(), vec![s.experts, d]));
            for e in 0..s.experts {
                let inner = s.expert_inner;
                layer.extend([
                    (format!("mlp.experts.{e}.gate_proj.weight"), vec![inner, d]),
                    (format!("mlp.experts.{e}.up_proj.weight"), vec![inner, d]),
                    (format!("mlp.experts.{e}.down_proj.weight"), vec![d, inner]),
                ]);
            }
        }
        for (name, shape) in layer {
            tensors.push((format!("model.layers.{i}.{name}"), shape));
        }
    }

    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, shape) in &tensors {
        let bytes = shape.iter().product::<usize>() * 4;
        header.insert(name.clone(), serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + bytes]}));
        offset += bytes;
    }
    let header = serde_json::to_string(&header).map_err(|e| e.to_string())?;
    let mut out = std::io::BufWriter::new(std::fs::File::create(dir.join("model.safetensors")).map_err(io)?);
    out.write_all(&(header.len() as u64).to_le_bytes()).map_err(io)?;
    out.write_all(header.as_bytes()).map_err(io)?;

    let mut seed = 0x2545_F491u32;
    for (_, shape) in &tensors {
        // Matrices get small values around zero, scaled down with width so
        // activations stay bounded; norm weights sit near one.
        let (centre, spread) = if shape.len() == 1 { (1.0, 0.2) } else { (0.0, 2.0 / (shape[1] as f32).sqrt()) };
        for _ in 0..shape.iter().product::<usize>() {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let unit = (seed >> 8) as f32 / (1 << 24) as f32 - 0.5;
            out.write_all(&(centre + unit * spread).to_le_bytes()).map_err(io)?;
        }
    }
    out.flush().map_err(io)
}
