//! Model-declared output token suppression for Gemma-4.
use std::{io::ErrorKind, path::Path};

use serde_json::Value;

pub fn load_suppressed_tokens(dir: &Path, vocab: usize) -> Result<Vec<u32>, String> {
    let path = dir.join("generation_config.json");
    let read = match std::fs::read_to_string(&path) {
        Ok(read) => read,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(format!("{}: {err}", path.display())),
    };
    parse_suppressed_tokens(&read, vocab).map_err(|err| format!("{}: {err}", path.display()))
}

fn parse_suppressed_tokens(config: &str, vocab: usize) -> Result<Vec<u32>, String> {
    let config: Value = serde_json::from_str(config).map_err(|err| err.to_string())?;
    let fields = config.as_object().ok_or("generation_config.json must contain a JSON object")?;
    let ids = match fields.get("suppress_tokens") {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(ids)) => ids,
        Some(_) => return Err("suppress_tokens must be an array of token IDs or null".into()),
    };
    let mut unique = Vec::with_capacity(ids.len());
    for id in ids {
        let token = id.as_u64().and_then(|id| u32::try_from(id).ok())
            .filter(|&id| (id as usize) < vocab)
            .ok_or_else(|| format!("invalid suppress_tokens ID {id} for output vocabulary of size {vocab}"))?;
        unique.push(token);
    }
    unique.sort_unstable();
    unique.dedup();
    if !unique.is_empty() && unique.len() == vocab {
        return Err("suppress_tokens excludes the entire output vocabulary".into());
    }
    Ok(unique)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_policy_file_contract() {
        use std::fs;
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap();
        let dir = std::env::temp_dir().join(format!("gemma4-policy-{}-{}", std::process::id(), stamp.as_nanos()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("generation_config.json");
        assert_eq!(load_suppressed_tokens(&dir, 5).unwrap(), Vec::<u32>::new());
        for (contents, expected) in [
            (r#"{"eos_token_id":[2,3]}"#, &[][..]),
            (r#"{"suppress_tokens":null}"#, &[]),
            (r#"{"suppress_tokens":[]}"#, &[]),
            (r#"{"suppress_tokens":[4,1,4]}"#, &[1, 4]),
        ] {
            fs::write(&path, contents).unwrap();
            assert_eq!(load_suppressed_tokens(&dir, 5).unwrap(), expected);
        }
        for invalid in [b"{".as_slice(), b"[]", &[0xff]] {
            fs::write(&path, invalid).unwrap();
            assert!(load_suppressed_tokens(&dir, 5).unwrap_err().contains("generation_config.json"));
        }
        fs::remove_file(&path).unwrap();
        // A directory at the file path yields a read error on Windows and Unix.
        fs::create_dir(&path).unwrap();
        assert!(load_suppressed_tokens(&dir, 5).unwrap_err().contains("generation_config.json"));
        fs::remove_dir(&path).unwrap();
        fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn validates_model_suppression() {
        for config in ["{}", r#"{"suppress_tokens":null}"#, r#"{"suppress_tokens":[]}"#] {
            assert!(parse_suppressed_tokens(config, 5).unwrap().is_empty());
        }
        assert_eq!(parse_suppressed_tokens(r#"{"suppress_tokens":[4,1,4],"eos_token_id":[2,3]}"#, 5).unwrap(), [1,4]);
        for config in [
            "{", "[]", r#"{"suppress_tokens":true}"#, r#"{"suppress_tokens":[-1]}"#,
            r#"{"suppress_tokens":[1.5]}"#, r#"{"suppress_tokens":["1"]}"#,
            r#"{"suppress_tokens":[null]}"#, r#"{"suppress_tokens":[5]}"#,
            r#"{"suppress_tokens":[4294967296]}"#, r#"{"suppress_tokens":[0,1,2,3,4]}"#,
        ] {
            assert!(parse_suppressed_tokens(config, 5).is_err(), "{config}");
        }
    }
}
