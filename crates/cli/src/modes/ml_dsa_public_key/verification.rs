use super::*;
use ml_dsa::{
    MlDsa65, SigningKey,
    signature::{Keypair, Signer, Verifier},
};

impl Prepared<'_> {
    /// Full FIPS 204 key generation with an independent implementation, then
    /// a sign/verify round trip, before any key is printed. `Ok(None)` is a
    /// consistent key that passed the `rho` filter but not the exact base58
    /// prefix; any inconsistency is an error.
    pub(super) fn verify_winner(&self, winner: &Winner) -> Result<Option<Vec<u8>>, String> {
        let signing = SigningKey::<MlDsa65>::from_seed(&(*winner.seed).into());
        let verifying = signing.verifying_key();
        let public = verifying.encode().to_vec();
        if public.len() != logic::modes::ml_dsa_public_key::PUBLIC_KEY_BYTES
            || public[..RHO_BYTES] != winner.rho
            || !self.passes_filter(&winner.rho)
        {
            return Err("ML-DSA winner failed verification".into());
        }
        let message = b"vanity-miner ml-dsa winner self-check";
        let signature = signing.sign(message);
        verifying
            .verify(message, &signature)
            .map_err(|_| "ML-DSA winner failed sign/verify verification")?;
        if let Some(prefix) = &self.config.base58_prefix
            && !base58::encode(&public).starts_with(prefix.as_str())
        {
            return Ok(None);
        }
        Ok(Some(public))
    }

    pub(super) fn format_winner(&self, winner: Winner) -> Result<Option<String>, String> {
        let Some(public) = self.verify_winner(&winner)? else {
            return Ok(None);
        };
        let base58 = match self.config.base58_prefix {
            Some(_) => format!(
                "\n[ml-dsa-65] public_key_base58={}",
                base58::encode(&public)
            ),
            None => String::new(),
        };
        Ok(Some(format!(
            "[ml-dsa-65] public_key={}{base58}\n[ml-dsa-65] seed={}",
            hex::encode(public),
            hex::encode(*winner.seed),
        )))
    }
}
