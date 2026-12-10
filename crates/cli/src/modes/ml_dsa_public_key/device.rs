use super::*;

impl Prepared<'_> {
    pub(super) fn search_device(
        &self,
        control: &SearchControl,
        device: &mut EvaluateBatch<'_>,
    ) -> Result<Option<String>, String> {
        use logic::modes::ml_dsa_public_key::MlDsaPublicRequest;
        let request = Zeroizing::new(MlDsaPublicRequest {
            seed: *self.seed,
            worker: 0,
        });
        crate::runner::batches::search(
            |start, count| device(&request, &self.pattern, &[], start, count),
            u64::MAX,
            control,
            |counter, bytes| {
                let winner = self.winner(0, counter);
                if bytes[..RHO_BYTES] != winner.rho || bytes[RHO_BYTES..].iter().any(|&b| b != 0) {
                    return Err("device ML-DSA candidate failed verification".into());
                }
                self.format_winner(winner).map(Some)
            },
        )
    }
}
