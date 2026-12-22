//! Built-in Rule Presets compiled directly from strongly-typed TypeScript (`rules/*.ts`)
//! via the embedded Oxc + Boa TypeScript frontend (`ts_frontend::eval_ts_to_rule_spec`).
//!
//! Single source of truth: `rules/*.ts`! Zero duplicated Rust/JSON rule definitions.

use crate::ir::RuleSpec;
use crate::ts_frontend::eval_ts_to_rule_spec;

pub const TS_DOUDIZHU_54: &str = include_str!("../rules/doudizhu_54.ts");
pub const TS_GUANDAN_108: &str = include_str!("../rules/guandan_108.ts");
pub const TS_MAHJONG_136: &str = include_str!("../rules/mahjong_136.ts");
pub const TS_MAHJONG_SICHUAN_108: &str = include_str!("../rules/mahjong_sichuan_108.ts");
pub const TS_DOUDIZHU_2P_46: &str = include_str!("../rules/doudizhu_2p_46.ts");

pub fn all_builtin_ts_sources() -> Vec<(&'static str, &'static str)> {
    vec![
        ("doudizhu_54", TS_DOUDIZHU_54),
        ("guandan_108", TS_GUANDAN_108),
        ("mahjong_136", TS_MAHJONG_136),
        ("mahjong_sichuan_108", TS_MAHJONG_SICHUAN_108),
        ("doudizhu_2p_46", TS_DOUDIZHU_2P_46),
    ]
}

pub fn all_builtin_rule_specs() -> Vec<(&'static str, RuleSpec)> {
    all_builtin_ts_sources()
        .into_iter()
        .map(|(key, ts_src)| {
            let spec = eval_ts_to_rule_spec(ts_src, &format!("{}.ts", key))
                .unwrap_or_else(|e| panic!("Builtin TS rule {}.ts failed to compile: {}", key, e));
            (key, spec)
        })
        .collect()
}

pub fn build_doudizhu_54_spec() -> RuleSpec {
    eval_ts_to_rule_spec(TS_DOUDIZHU_54, "doudizhu_54.ts").expect("compile doudizhu_54.ts")
}

pub fn build_guandan_108_spec(level_base_power: i32) -> RuleSpec {
    let mut spec =
        eval_ts_to_rule_spec(TS_GUANDAN_108, "guandan_108.ts").expect("compile guandan_108.ts");
    if level_base_power != 7 {
        spec.setup.init_counters = vec![(0, level_base_power)];
        spec.title = format!(
            "掼蛋 (108张 · TS强类型规则 · 2v2对家 · 打{} · ♥{}逢人配 · 进还贡/抗贡)",
            level_base_power, level_base_power
        );
    }
    spec
}

pub fn build_mahjong_136_spec() -> RuleSpec {
    eval_ts_to_rule_spec(TS_MAHJONG_136, "mahjong_136.ts").expect("compile mahjong_136.ts")
}

pub fn build_sichuan_bloody_mahjong_108_spec() -> RuleSpec {
    eval_ts_to_rule_spec(TS_MAHJONG_SICHUAN_108, "mahjong_sichuan_108.ts")
        .expect("compile mahjong_sichuan_108.ts")
}

pub fn build_doudizhu_2p_46_spec() -> RuleSpec {
    eval_ts_to_rule_spec(TS_DOUDIZHU_2P_46, "doudizhu_2p_46.ts")
        .expect("compile doudizhu_2p_46.ts")
}
