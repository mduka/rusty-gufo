//! What a binding holds, for the tests that check all of it.

#![allow(dead_code)]

use gufo_nemochonk_nano::weights::{
    FfnLayers, HcWeights, MixerWeights, MoeWeights, MqaWeights, MtpWeights, TensorRef, TrunkWeights,
};

/// Every tensor of a trunk, block by block.
pub fn trunk_bound(weights: &TrunkWeights) -> Vec<TensorRef> {
    let TrunkWeights { config: _, token_embd, output, output_norm, hc_head_read, blocks } = weights;
    let mut bound = vec![*token_embd, *output, *output_norm, *hc_head_read];
    for block in blocks {
        bound.push(block.attn_norm);
        bound.extend(hyper_connection(&block.hc_attn));
        match &block.mixer {
            MixerWeights::Gdp(g) => bound.extend([
                g.q, g.k, g.v, g.gate, g.out, g.alpha, g.beta, g.conv, g.a, g.dt_bias, g.norm,
            ]),
            MixerWeights::Mqa(m) => bound.extend(mqa(m)),
        }
        let Some(ffn) = &block.ffn else { continue };
        bound.push(ffn.norm);
        bound.extend(hyper_connection(&ffn.hc));
        match &ffn.layers {
            FfnLayers::Dense { up, down } => bound.extend([*up, *down]),
            FfnLayers::Moe { hc_read, moe: experts } => {
                bound.push(*hc_read);
                bound.extend(moe(experts));
            }
        }
    }
    bound
}

/// Every tensor of an MTP sidecar.
pub fn mtp_bound(weights: &MtpWeights) -> Vec<TensorRef> {
    let w = weights;
    let mut bound = vec![w.eh_proj, w.enorm, w.hnorm, w.shared_head_norm, w.attn_norm, w.ffn_norm];
    bound.extend(mqa(&w.mqa));
    bound.extend(moe(&w.moe));
    bound
}

fn hyper_connection(hc: &HcWeights) -> [TensorRef; 3] {
    [hc.read, hc.write, hc.mix]
}

fn mqa(m: &MqaWeights) -> [TensorRef; 11] {
    [
        m.q,
        m.k,
        m.v,
        m.out,
        m.idx_k,
        m.idx_q_b,
        m.idx_k_norm,
        m.idx_k_norm_b,
        m.idx_q_norm,
        m.idx_q_norm_b,
        m.idx_proj,
    ]
}

fn moe(m: &MoeWeights) -> [TensorRef; 10] {
    [
        m.router,
        m.router_bias,
        m.latent_down,
        m.latent_up,
        m.routed_norm,
        m.pre_exp_norm,
        m.up_exps,
        m.down_exps,
        m.up_shexp,
        m.down_shexp,
    ]
}
