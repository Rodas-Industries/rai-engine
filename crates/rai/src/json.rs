//! JSON helpers shared by the task system and the configuration layer.

use crate::{Error, Result};
use base64::Engine as _;
use serde_json::Value;

/// Deep-merge `over` into `base`: objects are merged key by key, any other
/// value in `over` replaces the one in `base`. `null` in `over` removes a key.
pub fn merge(base: &mut Value, over: &Value) {
    match (base, over) {
        (Value::Object(b), Value::Object(o)) => {
            for (k, v) in o {
                if v.is_null() {
                    b.remove(k);
                } else if let Some(slot) = b.get_mut(k) {
                    merge(slot, v);
                } else {
                    b.insert(k.clone(), v.clone());
                }
            }
        }
        (b, o) => *b = o.clone(),
    }
}

pub fn str_field<'a>(req: &'a Value, key: &str) -> Result<&'a str> {
    req.get(key).and_then(Value::as_str).ok_or_else(|| Error::request(format!("missing string field '{key}'")))
}

pub fn opt_str<'a>(req: &'a Value, key: &str) -> Option<&'a str> {
    req.get(key).and_then(Value::as_str)
}

pub fn opt_usize(req: &Value, key: &str) -> Option<usize> {
    req.get(key).and_then(Value::as_u64).map(|v| v as usize)
}

pub fn opt_f32(req: &Value, key: &str) -> Option<f32> {
    req.get(key).and_then(Value::as_f64).map(|v| v as f32)
}

pub fn b64_encode(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// Decode a media payload. Accepts plain base64 or a `data:<mime>;base64,` URL.
/// Files and remote URLs are intentionally NOT accepted: the engine never
/// touches the filesystem or the network on behalf of a request.
pub fn decode_media(value: &Value, max_bytes: usize) -> Result<Vec<u8>> {
    let s = match value {
        Value::String(s) => s.as_str(),
        Value::Object(o) => o
            .get("data")
            .or_else(|| o.get("url"))
            .or_else(|| o.get("b64"))
            .and_then(Value::as_str)
            .ok_or_else(|| Error::request("media object needs a 'data' (base64 or data URL) field"))?,
        _ => return Err(Error::request("media must be a base64 string or {\"data\": ...}")),
    };
    let payload = if let Some(rest) = s.strip_prefix("data:") {
        let idx = rest.find(";base64,").ok_or_else(|| Error::request("data URL must be base64-encoded"))?;
        &rest[idx + 8..]
    } else if s.starts_with("http://") || s.starts_with("https://") || s.starts_with("file:") {
        return Err(Error::request("remote/file URLs are not fetched by the engine; send base64 data instead"));
    } else {
        s
    };
    if payload.len() / 4 * 3 > max_bytes {
        return Err(Error::request(format!("media payload larger than limit ({max_bytes} bytes)")));
    }
    base64::engine::general_purpose::STANDARD
        .decode(payload.trim())
        .map_err(|e| Error::request(format!("invalid base64 media: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn merge_objects() {
        let mut a = json!({"a": 1, "b": {"c": 2, "d": 3}});
        merge(&mut a, &json!({"b": {"c": 5, "d": null}, "e": true}));
        assert_eq!(a, json!({"a": 1, "b": {"c": 5}, "e": true}));
    }

    #[test]
    fn media_rejects_urls() {
        assert!(decode_media(&json!("https://x/y.png"), 10).is_err());
        assert_eq!(decode_media(&json!("data:image/png;base64,AAEC"), 10).unwrap(), vec![0, 1, 2]);
    }
}
