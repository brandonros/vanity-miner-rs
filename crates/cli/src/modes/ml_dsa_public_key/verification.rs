use super::*;
use ml_dsa::{
    MlDsa65, SigningKey,
    signature::{Keypair, Signer, Verifier},
};

impl Prepared<'_> {
    /// Full FIPS 204 key generation with an independent implementation, then
    /// a sign/verify round trip, before any key is printed.
    pub(super) fn verify_winner(&self, winner: &Winner) -> Result<Vec<u8>, String> {
        let signing = SigningKey::<MlDsa65>::from_seed(&(*winner.seed).into());
        let verifying = signing.verifying_key();
        let public = verifying.encode().to_vec();
        if public.len() != logic::modes::ml_dsa_public_key::PUBLIC_KEY_BYTES
            || public[..RHO_BYTES] != winner.rho
            || !self.pattern.matches(&public[..RHO_BYTES])
        {
            return Err("ML-DSA winner failed verification".into());
        }
        let message = b"vanity-miner ml-dsa winner self-check";
        let signature = signing.sign(message);
        verifying
            .verify(message, &signature)
            .map_err(|_| "ML-DSA winner failed sign/verify verification")?;
        Ok(public)
    }

    pub(super) fn format_winner(&self, winner: Winner) -> Result<String, String> {
        let public = self.verify_winner(&winner)?;
        Ok(format!(
            "[ml-dsa-65] public_key={}\n[ml-dsa-65] seed={}",
            hex::encode(public),
            hex::encode(*winner.seed),
        ))
    }
}
