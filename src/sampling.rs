use anyhow::{Result, ensure};
use serde::Deserialize;

/// Per-stage overrides. Missing fields use the ACE Flash recipe for that stage.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Sampling {
    pub plan: StageSampling,
    pub abc: StageSampling,
    pub music: StageSampling,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct StageSampling {
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub penalty: Option<f32>,
    pub window: Option<usize>,
}

impl Sampling {
    pub fn validate(&self) -> Result<()> {
        for (stage, s) in [
            ("plan", self.plan),
            ("abc", self.abc),
            ("music", self.music),
        ] {
            macro_rules! check {
                ($field:ident, $range:expr) => {
                    ensure!(
                        s.$field.is_none_or(|v| ($range).contains(&v)),
                        "sampling.{}.{} must be in {}",
                        stage,
                        stringify!($field),
                        stringify!($range)
                    )
                };
            }
            check!(temperature, 0.05..=2.0);
            check!(top_k, 1..=1000);
            check!(top_p, 0.01..=1.0);
            check!(penalty, 1.0..=2.0);
            check!(window, 0..=100);
        }
        Ok(())
    }
}
