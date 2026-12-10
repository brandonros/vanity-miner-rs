use super::*;
use logic::search::candidate_result::BatchResult;

fn evaluate_batch(
    request: &logic::modes::ml_dsa_public_key::MlDsaPublicRequest,
    pattern: &HexPattern,
    _message: &[u8],
    start: u64,
    count: u32,
) -> Result<BatchResult, String> {
    crate::modes::tests::evaluate_batch(start, count, |counter| {
        logic::modes::ml_dsa_public_key::ml_dsa_public(request, counter, pattern)
    })
}

fn config(prefix: &str) -> PublicKeySearch {
    PublicKeySearch {
        prefix: prefix.into(),
        base58_prefix: None,
        workers: 4,
    }
}

fn base58_config(prefix: &str) -> PublicKeySearch {
    PublicKeySearch {
        base58_prefix: Some(prefix.into()),
        ..config("")
    }
}

#[test]
fn rejects_overlong_and_malformed_prefixes() {
    assert!(config(&"a".repeat(64)).validate().is_ok());
    assert!(config(&"a".repeat(65)).validate().is_err());
    assert!(config("0x12").validate().is_err());
    assert!(
        PublicKeySearch {
            workers: 0,
            ..config("")
        }
        .validate()
        .is_err()
    );
}

#[test]
fn device_winner_must_match_host_reconstruction() {
    let mut corrupt = |_: &logic::modes::ml_dsa_public_key::MlDsaPublicRequest,
                       _: &HexPattern,
                       _: &[u8],
                       _: u64,
                       _: u32| {
        let mut results = BatchResult::EMPTY;
        results.matches = 1;
        results.lane = 0;
        results.candidate.status = 1; // All-zero rho, claimed as a winner.
        Ok(results)
    };
    let rejected = run_device(&config(""), Arc::new(SearchControl::new()), &mut corrupt);
    assert!(matches!(rejected, Err(error) if error.contains("failed verification")));
}

#[test]
fn device_streaming_reports_every_match() {
    crate::modes::tests::assert_continuous(2, |control| {
        run_device(&config(""), control, &mut evaluate_batch).map(|_| ())
    });
}

#[test]
fn cpu_and_device_find_interoperable_keys() {
    for device in [false, true] {
        let config = config("ab");
        let control = Arc::new(SearchControl::new());
        let report = if device {
            run_device(&config, control, &mut evaluate_batch)
        } else {
            run_cpu(&config, control)
        }
        .unwrap();
        assert!(report.found && report.candidates_tested > 0);
        let record = report.output.unwrap();
        let public = crate::modes::tests::console_field(&record, "public_key");
        let seed = crate::modes::tests::console_field(&record, "seed");
        assert_eq!(public.len(), 1952);
        assert_eq!(public[0], 0xab);
        assert_openssl_agrees(&seed, &public);
    }
}

/// OpenSSL 3.5+ derives the same public key from the printed seed.
fn assert_openssl_agrees(seed: &[u8], public: &[u8]) {
    let supported = std::process::Command::new("openssl")
        .args(["list", "-signature-algorithms"])
        .output()
        .is_ok_and(|out| String::from_utf8_lossy(&out.stdout).contains("ML-DSA-65"));
    if !supported {
        return;
    }
    let mut random = [0; 16];
    OsRng.fill_bytes(&mut random);
    let dir = std::env::temp_dir().join(format!("vanity-ml-dsa-test-{}", hex::encode(random)));
    std::fs::create_dir(&dir).unwrap();
    let key = dir.join("key.pem");
    let generated = std::process::Command::new("openssl")
        .args(["genpkey", "-algorithm", "ML-DSA-65", "-pkeyopt"])
        .arg(format!("hexseed:{}", hex::encode(seed)))
        .arg("-out")
        .arg(&key)
        .output()
        .unwrap();
    let exported = std::process::Command::new("openssl")
        .args(["pkey", "-pubout", "-outform", "DER", "-in"])
        .arg(&key)
        .output()
        .unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(generated.status.success() && exported.status.success());
    // SubjectPublicKeyInfo: a fixed 22-byte header, then the raw key.
    assert_eq!(&exported.stdout[22..], public);
}

fn text_field<'a>(record: &'a str, name: &str) -> &'a str {
    record
        .lines()
        .find_map(|line| {
            line.split_once("] ")?
                .1
                .strip_prefix(name)?
                .strip_prefix('=')
        })
        .expect("missing console output field")
}

#[test]
fn cpu_and_device_find_base58_prefixes() {
    for (prefix, device) in [("2a", false), ("2a", true), ("Ab", false)] {
        let config = base58_config(prefix);
        let control = Arc::new(SearchControl::new());
        let report = if device {
            run_device(&config, control, &mut evaluate_batch)
        } else {
            run_cpu(&config, control)
        }
        .unwrap();
        let record = report.output.unwrap();
        let public = crate::modes::tests::console_field(&record, "public_key");
        let encoded = text_field(&record, "public_key_base58");
        assert!(encoded.starts_with(prefix));
        assert_eq!(encoded, base58::encode(&public));
    }
}

#[test]
fn base58_and_hex_prefixes_are_exclusive() {
    use crate::args::Cli;
    use clap::Parser;
    let parse = |argv: &[&str]| {
        let mut full = vec!["vanity-miner", "ml-dsa-public-key-vanity"];
        full.extend(argv);
        Cli::try_parse_from(full).map(|cli| cli.command.validate())
    };
    assert!(parse(&["--base58-prefix", "Near"]).unwrap().is_ok());
    assert!(parse(&["--prefix", "ab", "--base58-prefix", "Near"]).is_err());
    assert!(parse(&["--base58-prefix", "0x"]).unwrap().is_err());
    assert!(base58_config("2").work_bits().unwrap() < base58_config("z").work_bits().unwrap());
}
