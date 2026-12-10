use super::*;

impl Prepared<'_> {
    pub(super) fn search_cpu(&self, control: &SearchControl) -> Result<Option<Winner>, String> {
        let config = self.config;
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for worker in 0..config.workers {
                handles.push(scope.spawn(move || -> Result<Option<Winner>, String> {
                    let _cancel_on_exit = control.cancel_on_exit();
                    while let Some(batch) = control.reserve_batch(256) {
                        for counter in batch {
                            if control.stopped() {
                                return Ok(None);
                            }
                            let winner = self.winner(worker as u64, counter);
                            control.add_tested(1);
                            if !self.passes_filter(&winner.rho) {
                                continue;
                            }
                            match self.verify_winner(&winner) {
                                Ok(Some(_)) => {}
                                // Straddled a truncated base58 bound: not a match.
                                Ok(None) => continue,
                                Err(error) => {
                                    control.cancel();
                                    return Err(error);
                                }
                            }
                            if control.claim_verified_winner() {
                                return Ok(Some(winner));
                            }
                            return Ok(None);
                        }
                    }
                    Ok(None)
                }));
            }
            crate::runner::workers::join(handles, control, "ML-DSA search worker panicked")
        })
    }
}

#[cfg(not(feature = "gpu"))]
pub fn run(
    args: &crate::modes::ml_dsa_public_key::args::MlDsaPublicArgs,
    workers: usize,
    stats: std::sync::Arc<crate::runner::progress::GlobalStats>,
) -> crate::runner::RunResult {
    use crate::runner::{progress::estimate, session::run_controlled};
    let config = args.config(workers);
    estimate(config.work_bits()?);
    run_controlled(stats, "keys", |control| {
        crate::modes::ml_dsa_public_key::run_cpu(&config, control).map(|report| report.found)
    })
}
