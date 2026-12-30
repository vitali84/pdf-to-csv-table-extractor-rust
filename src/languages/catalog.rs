use std::fmt;
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{PdfToCsvError, Result};

/// Origin of a [`LanguagePack`] entry in the language registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LanguageSource {
    Builtin,
    Installed,
    Registered,
}

impl LanguageSource {
    /// Return the lowercase string label used in CLI and JSON output.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Builtin => "builtin",
            Self::Installed => "installed",
            Self::Registered => "registered",
        }
    }
}

impl fmt::Display for LanguageSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Horizontal padding mode expected by the recognition ONNX model.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RecPadMode {
    #[default]
    Zero,
    White,
}

impl RecPadMode {
    /// Return the lowercase identifier stored in `language.json`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::White => "white",
        }
    }
}

impl fmt::Display for RecPadMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Verified upstream model or charset artifact stored under `<lang_dir>/rapidocr/`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PinnedModelFile {
    pub filename: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
}

/// RapidOCR ONNX recognition route for a `LangRec` identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RapidOcrRoute {
    pub lang_rec: &'static str,
    pub ocr_version: &'static str,
    pub model_type: &'static str,
    pub model: PinnedModelFile,
}

/// Built-in non-RapidOCR verified ONNX model specification (e.g. Hebrew SVTRv2 CTC).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExternalModelSpec {
    pub code: &'static str,
    pub model: PinnedModelFile,
    pub keys: PinnedModelFile,
    pub rec_pad_mode: RecPadMode,
    pub target_label: &'static str,
}

/// Shared RapidOCR v3.10.0 PP-OCRv6 small text detection model.
pub const PP_OCRV6_DET_SMALL: PinnedModelFile = PinnedModelFile {
    filename: "PP-OCRv6_det_small.onnx",
    url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/det/PP-OCRv6_det_small.onnx",
    sha256: "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
};

/// RapidOCR v3.10.0 PP-OCRv4 mobile textline orientation classifier.
pub const CH_PPOCR_MOBILE_V2_CLS: PinnedModelFile = PinnedModelFile {
    filename: "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
    url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_mobile.onnx",
    sha256: "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
};

const PP_OCRV6_REC_SMALL: PinnedModelFile = PinnedModelFile {
    filename: "PP-OCRv6_rec_small.onnx",
    url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx",
    sha256: "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
};

const LATIN_PP_OCRV5_REC_MOBILE: PinnedModelFile = PinnedModelFile {
    filename: "latin_PP-OCRv5_rec_mobile.onnx",
    url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/latin_PP-OCRv5_rec_mobile.onnx",
    sha256: "b20bd37c168a570f583afbc8cd7925603890efbcdc000a59e22c269d160b5f5a",
};

const CYRILLIC_PP_OCRV5_REC_MOBILE: PinnedModelFile = PinnedModelFile {
    filename: "cyrillic_PP-OCRv5_rec_mobile.onnx",
    url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/cyrillic_PP-OCRv5_rec_mobile.onnx",
    sha256: "90f761b4bfcce0c8c561c0cb5c887b0971d3ec01c32164bdf7374a35b0982711",
};

const ESLAV_PP_OCRV5_REC_MOBILE: PinnedModelFile = PinnedModelFile {
    filename: "eslav_PP-OCRv5_rec_mobile.onnx",
    url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/eslav_PP-OCRv5_rec_mobile.onnx",
    sha256: "08705d6721849b1347d26187f15a5e362c431963a2a62bfff4feac578c489aab",
};

const ARABIC_PP_OCRV5_REC_MOBILE: PinnedModelFile = PinnedModelFile {
    filename: "arabic_PP-OCRv5_rec_mobile.onnx",
    url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/arabic_PP-OCRv5_rec_mobile.onnx",
    sha256: "c1192e632d0baa9146ae5b756a0e635e3dc63c1733737ebfd1629e87144e9295",
};

const KOREAN_PP_OCRV5_REC_MOBILE: PinnedModelFile = PinnedModelFile {
    filename: "korean_PP-OCRv5_rec_mobile.onnx",
    url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/korean_PP-OCRv5_rec_mobile.onnx",
    sha256: "cd6e2ea50f6943ca7271eb8c56a877a5a90720b7047fe9c41a2e541a25773c9b",
};

const DEVANAGARI_PP_OCRV5_REC_MOBILE: PinnedModelFile = PinnedModelFile {
    filename: "devanagari_PP-OCRv5_rec_mobile.onnx",
    url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/devanagari_PP-OCRv5_rec_mobile.onnx",
    sha256: "d6f0a906580e3fa6b324a318718f1f31f268b6ea8ef985f91c2012a37f52c91e",
};

const TH_PP_OCRV5_REC_MOBILE: PinnedModelFile = PinnedModelFile {
    filename: "th_PP-OCRv5_rec_mobile.onnx",
    url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/th_PP-OCRv5_rec_mobile.onnx",
    sha256: "de541dd83161c241ff426f7ecfd602a0ba77d686cf3ab9a6c255ea82fd08006e",
};

const EL_PP_OCRV5_REC_MOBILE: PinnedModelFile = PinnedModelFile {
    filename: "el_PP-OCRv5_rec_mobile.onnx",
    url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/el_PP-OCRv5_rec_mobile.onnx",
    sha256: "b4368bccd557123c702b7549fee6cd1e94b581337d1c9b65310f109131542b7f",
};

const TA_PP_OCRV5_REC_MOBILE: PinnedModelFile = PinnedModelFile {
    filename: "ta_PP-OCRv5_rec_mobile.onnx",
    url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/ta_PP-OCRv5_rec_mobile.onnx",
    sha256: "a42448808b7dea87597336f12438935f40353f1949e8360acd9e06b4da21bfe1",
};

const TE_PP_OCRV5_REC_MOBILE: PinnedModelFile = PinnedModelFile {
    filename: "te_PP-OCRv5_rec_mobile.onnx",
    url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/te_PP-OCRv5_rec_mobile.onnx",
    sha256: "a3690451b50028a09a3316a1274f7c05728151ea3f8fd392696397a7fefcbd92",
};

const KA_PP_OCRV4_REC_MOBILE: PinnedModelFile = PinnedModelFile {
    filename: "ka_PP-OCRv4_rec_mobile.onnx",
    url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv4/rec/ka_PP-OCRv4_rec_mobile.onnx",
    sha256: "9c1e186ea1d13cf6c853e57b42d382c3961fdd6acc2409e0d0dc44defc9f152b",
};

/// Apache-2.0 Hebrew SVTRv2 INT8 CTC ONNX model from `Rivok/paddleocr-hebrew`.
pub const HE_MODEL_FILE: PinnedModelFile = PinnedModelFile {
    filename: "he_svtrv2_ctc_int8.onnx",
    url: "https://huggingface.co/Rivok/paddleocr-hebrew/resolve/main/server-svtrv2/ctc.int8.onnx",
    sha256: "c1121cc6470eefe091cfaa72cd72ee5d257f9adde57badb1bbf54297622830d7",
};

/// Character dictionary for [`HE_MODEL_FILE`].
pub const HE_KEYS_FILE: PinnedModelFile = PinnedModelFile {
    filename: "he_charset_v2f.txt",
    url: "https://huggingface.co/Rivok/paddleocr-hebrew/resolve/main/charset_v2f.txt",
    sha256: "1bdb9e6baaf155ba0661c1a0687bd84ad2bb140a912e0a7c8e5c10eb496b4766",
};

const HE_EXTERNAL_SPEC: ExternalModelSpec = ExternalModelSpec {
    code: "he",
    model: HE_MODEL_FILE,
    keys: HE_KEYS_FILE,
    rec_pad_mode: RecPadMode::White,
    target_label: "SVTRv2-CTC (he)",
};

const VALID_RAPIDOCR_LANGS: &[&str] = &[
    "ARABIC",
    "CH",
    "CHINESE_CHT",
    "CYRILLIC",
    "DEVANAGARI",
    "EL",
    "EN",
    "ESLAV",
    "JAPAN",
    "KA",
    "KOREAN",
    "LATIN",
    "TA",
    "TE",
    "TH",
];

const RAPIDOCR_ROUTES: &[RapidOcrRoute] = &[
    RapidOcrRoute {
        lang_rec: "EN",
        ocr_version: "PP-OCRv6",
        model_type: "small",
        model: PP_OCRV6_REC_SMALL,
    },
    RapidOcrRoute {
        lang_rec: "CH",
        ocr_version: "PP-OCRv6",
        model_type: "small",
        model: PP_OCRV6_REC_SMALL,
    },
    RapidOcrRoute {
        lang_rec: "CHINESE_CHT",
        ocr_version: "PP-OCRv6",
        model_type: "small",
        model: PP_OCRV6_REC_SMALL,
    },
    RapidOcrRoute {
        lang_rec: "JAPAN",
        ocr_version: "PP-OCRv6",
        model_type: "small",
        model: PP_OCRV6_REC_SMALL,
    },
    RapidOcrRoute {
        lang_rec: "LATIN",
        ocr_version: "PP-OCRv5",
        model_type: "mobile",
        model: LATIN_PP_OCRV5_REC_MOBILE,
    },
    RapidOcrRoute {
        lang_rec: "CYRILLIC",
        ocr_version: "PP-OCRv5",
        model_type: "mobile",
        model: CYRILLIC_PP_OCRV5_REC_MOBILE,
    },
    RapidOcrRoute {
        lang_rec: "ESLAV",
        ocr_version: "PP-OCRv5",
        model_type: "mobile",
        model: ESLAV_PP_OCRV5_REC_MOBILE,
    },
    RapidOcrRoute {
        lang_rec: "ARABIC",
        ocr_version: "PP-OCRv5",
        model_type: "mobile",
        model: ARABIC_PP_OCRV5_REC_MOBILE,
    },
    RapidOcrRoute {
        lang_rec: "KOREAN",
        ocr_version: "PP-OCRv5",
        model_type: "mobile",
        model: KOREAN_PP_OCRV5_REC_MOBILE,
    },
    RapidOcrRoute {
        lang_rec: "DEVANAGARI",
        ocr_version: "PP-OCRv5",
        model_type: "mobile",
        model: DEVANAGARI_PP_OCRV5_REC_MOBILE,
    },
    RapidOcrRoute {
        lang_rec: "TH",
        ocr_version: "PP-OCRv5",
        model_type: "mobile",
        model: TH_PP_OCRV5_REC_MOBILE,
    },
    RapidOcrRoute {
        lang_rec: "EL",
        ocr_version: "PP-OCRv5",
        model_type: "mobile",
        model: EL_PP_OCRV5_REC_MOBILE,
    },
    RapidOcrRoute {
        lang_rec: "TA",
        ocr_version: "PP-OCRv5",
        model_type: "mobile",
        model: TA_PP_OCRV5_REC_MOBILE,
    },
    RapidOcrRoute {
        lang_rec: "TE",
        ocr_version: "PP-OCRv5",
        model_type: "mobile",
        model: TE_PP_OCRV5_REC_MOBILE,
    },
    RapidOcrRoute {
        lang_rec: "KA",
        ocr_version: "PP-OCRv4",
        model_type: "mobile",
        model: KA_PP_OCRV4_REC_MOBILE,
    },
];

/// Descriptor for a built-in, user-installed, or in-process registered OCR language.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanguagePack {
    pub code: String,
    pub name: String,
    pub aliases: Vec<String>,
    pub source: LanguageSource,
    pub rapidocr_lang: Option<String>,
    pub model_path: Option<PathBuf>,
    pub keys_path: Option<PathBuf>,
    pub det_model_path: Option<PathBuf>,
    pub rec_img_shape: Option<(usize, usize, usize)>,
    pub rec_pad_mode: RecPadMode,
    pub rtl: bool,
    pub description: String,
    pub pack_dir: Option<PathBuf>,
}

impl LanguagePack {
    /// Construct a minimal registered [`LanguagePack`] with default settings.
    pub fn new(code: impl Into<String>) -> Self {
        let raw = code.into();
        let clean = normalize_code(&raw);
        let fallback_name = clean.clone();
        Self {
            code: clean,
            name: fallback_name,
            aliases: Vec::new(),
            source: LanguageSource::Registered,
            rapidocr_lang: None,
            model_path: None,
            keys_path: None,
            det_model_path: None,
            rec_img_shape: None,
            rec_pad_mode: RecPadMode::Zero,
            rtl: false,
            description: String::new(),
            pack_dir: None,
        }
    }

    /// Serialize this pack into a `language.json`-compatible JSON object.
    pub fn to_json_value(&self, relative_to: Option<&Path>) -> Value {
        let fmt_path = |p: &Path| -> String {
            if let Some(base) = relative_to {
                let canon_base = fs::canonicalize(base).unwrap_or_else(|_| base.to_path_buf());
                let canon_p = fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
                if let Ok(rel) = canon_p.strip_prefix(&canon_base) {
                    return rel.to_string_lossy().into_owned();
                }
                if let Ok(rel) = p.strip_prefix(base) {
                    return rel.to_string_lossy().into_owned();
                }
            }
            p.to_string_lossy().into_owned()
        };

        let mut obj = Map::new();
        obj.insert("code".to_owned(), Value::String(self.code.clone()));
        let display_name = if self.name.is_empty() {
            &self.code
        } else {
            &self.name
        };
        obj.insert("name".to_owned(), Value::String(display_name.to_owned()));
        obj.insert(
            "aliases".to_owned(),
            Value::Array(self.aliases.iter().cloned().map(Value::String).collect()),
        );
        if let Some(rapid) = &self.rapidocr_lang {
            obj.insert("rapidocr_lang".to_owned(), Value::String(rapid.clone()));
        }
        if let Some(p) = &self.model_path {
            obj.insert("model_path".to_owned(), Value::String(fmt_path(p)));
        }
        if let Some(p) = &self.keys_path {
            obj.insert("keys_path".to_owned(), Value::String(fmt_path(p)));
        }
        if let Some(p) = &self.det_model_path {
            obj.insert("det_model_path".to_owned(), Value::String(fmt_path(p)));
        }
        if let Some((c, h, w)) = self.rec_img_shape {
            obj.insert(
                "rec_img_shape".to_owned(),
                Value::Array(vec![
                    Value::from(c as u64),
                    Value::from(h as u64),
                    Value::from(w as u64),
                ]),
            );
        }
        if self.rec_pad_mode != RecPadMode::Zero {
            obj.insert(
                "rec_pad_mode".to_owned(),
                Value::String(self.rec_pad_mode.as_str().to_owned()),
            );
        }
        if self.rtl {
            obj.insert("rtl".to_owned(), Value::Bool(true));
        }
        if !self.description.is_empty() {
            obj.insert(
                "description".to_owned(),
                Value::String(self.description.clone()),
            );
        }
        Value::Object(obj)
    }

    /// Parse a `language.json` value, enforcing canonical containment under `base_dir`
    /// when `strict_base_dir` is `true`.
    pub fn from_json_value(
        value: &Value,
        base_dir: Option<&Path>,
        source: LanguageSource,
        strict_base_dir: bool,
    ) -> Result<Self> {
        let obj = value.as_object().ok_or_else(|| {
            PdfToCsvError::InvalidConfig("`language.json` must contain a JSON object.".to_owned())
        })?;

        let raw_code = obj
            .get("code")
            .and_then(Value::as_str)
            .map(normalize_code)
            .unwrap_or_default();
        if !is_valid_pack_code(&raw_code) {
            return Err(PdfToCsvError::InvalidConfig(format!(
                "Invalid language code {raw_code:?}. Use lowercase letters, digits, '_' or '-'."
            )));
        }

        let resolved_base =
            base_dir.map(|dir| fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf()));

        let model_val = obj
            .get("model_path")
            .or_else(|| obj.get("rapidocr_model_path"));
        let keys_val = obj
            .get("keys_path")
            .or_else(|| obj.get("rapidocr_keys_path"));
        let det_val = obj
            .get("det_model_path")
            .or_else(|| obj.get("rapidocr_det_model_path"));

        let model_path = resolve_manifest_path(
            model_val,
            "model_path",
            resolved_base.as_deref(),
            strict_base_dir,
        )?;
        let keys_path = resolve_manifest_path(
            keys_val,
            "keys_path",
            resolved_base.as_deref(),
            strict_base_dir,
        )?;
        let det_model_path = resolve_manifest_path(
            det_val,
            "det_model_path",
            resolved_base.as_deref(),
            strict_base_dir,
        )?;

        let rec_img_shape = parse_rec_img_shape(
            obj.get("rec_img_shape")
                .or_else(|| obj.get("rapidocr_rec_img_shape")),
        )?;

        let aliases = obj
            .get("aliases")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();

        let rapidocr_lang = match obj.get("rapidocr_lang") {
            Some(Value::String(s)) if !s.trim().is_empty() => {
                let norm = s.trim().to_ascii_uppercase();
                if strict_base_dir {
                    Some(validate_rapidocr_lang_name(&norm)?)
                } else {
                    Some(norm)
                }
            }
            _ => None,
        };

        let rec_pad_mode = match obj.get("rec_pad_mode").and_then(Value::as_str) {
            Some(s) if s.trim().eq_ignore_ascii_case("white") => RecPadMode::White,
            _ => RecPadMode::Zero,
        };

        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&raw_code)
            .to_owned();

        let rtl = obj.get("rtl").and_then(Value::as_bool).unwrap_or(false);
        let description = obj
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();

        Ok(Self {
            code: raw_code,
            name,
            aliases,
            source,
            rapidocr_lang,
            model_path,
            keys_path,
            det_model_path,
            rec_img_shape,
            rec_pad_mode,
            rtl,
            description,
            pack_dir: resolved_base,
        })
    }
}

pub(crate) fn validate_rec_img_shape(
    shape: (usize, usize, usize),
) -> Result<(usize, usize, usize)> {
    let (c, h, w) = shape;
    if (c != 1 && c != 3) || h == 0 || w == 0 {
        return Err(PdfToCsvError::InvalidConfig(format!(
            "Invalid `rec_img_shape` ({c}, {h}, {w}): channels must be 1 or 3 and height/width must be > 0."
        )));
    }
    Ok((c, h, w))
}

fn parse_rec_img_shape(val: Option<&Value>) -> Result<Option<(usize, usize, usize)>> {
    let Some(val) = val else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let Some(arr) = val.as_array() else {
        return Err(PdfToCsvError::InvalidConfig(
            "`rec_img_shape` must be a 3-element integer array [channels, height, width]."
                .to_owned(),
        ));
    };
    if arr.len() != 3 {
        return Err(PdfToCsvError::InvalidConfig(
            "`rec_img_shape` must have exactly 3 elements.".to_owned(),
        ));
    }
    let mut dims = [0usize; 3];
    for (idx, elem) in arr.iter().enumerate() {
        let Some(v) = elem.as_u64() else {
            return Err(PdfToCsvError::InvalidConfig(
                "`rec_img_shape` elements must be positive integers.".to_owned(),
            ));
        };
        if v == 0 || v > usize::MAX as u64 {
            return Err(PdfToCsvError::InvalidConfig(
                "`rec_img_shape` elements must be positive integers.".to_owned(),
            ));
        }
        dims[idx] = v as usize;
    }
    validate_rec_img_shape((dims[0], dims[1], dims[2])).map(Some)
}

fn is_unsafe_absolute_raw(raw: &str) -> bool {
    raw.starts_with('/')
        || raw.starts_with('\\')
        || (raw.len() >= 2 && raw.as_bytes()[1] == b':')
        || Path::new(raw).is_absolute()
}

fn resolve_manifest_path(
    val: Option<&Value>,
    field_name: &str,
    canon_base: Option<&Path>,
    strict_base_dir: bool,
) -> Result<Option<PathBuf>> {
    let Some(val) = val else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let Some(raw_str) = val.as_str() else {
        return Err(PdfToCsvError::InvalidConfig(format!(
            "Expected string path for {field_name:?} in language.json"
        )));
    };
    if raw_str.trim().is_empty() {
        return Ok(None);
    }
    if raw_str.contains('\0') {
        return Err(PdfToCsvError::Security(format!(
            "Unsafe NUL byte in {field_name:?} in language.json"
        )));
    }

    if strict_base_dir && let Some(base) = canon_base {
        if is_unsafe_absolute_raw(raw_str) {
            return Err(PdfToCsvError::Security(format!(
                "Unsafe absolute path for {field_name:?} in language.json: {raw_str:?}"
            )));
        }

        let mut rel_parts: Vec<&str> = Vec::new();
        for seg in raw_str.split(['/', '\\']) {
            match seg {
                "" | "." => {}
                ".." => {
                    if rel_parts.pop().is_none() {
                        return Err(PdfToCsvError::Security(format!(
                            "Unsafe path escaping pack directory for {field_name:?} in language.json: {raw_str:?}"
                        )));
                    }
                }
                part => {
                    let comp = Path::new(part).components().next();
                    if matches!(comp, Some(Component::Normal(_))) {
                        rel_parts.push(part);
                    } else {
                        return Err(PdfToCsvError::Security(format!(
                            "Unsafe absolute path for {field_name:?} in language.json: {raw_str:?}"
                        )));
                    }
                }
            }
        }

        // Verify no existing segment along the path is a symlink that escapes `base`.
        let mut cursor = base.to_path_buf();
        if let Ok(meta) = fs::symlink_metadata(&cursor)
            && meta.file_type().is_symlink()
        {
            return Err(PdfToCsvError::Security(format!(
                "Symlink pack directory rejected for {field_name:?}: {}",
                cursor.display()
            )));
        }
        for seg in &rel_parts {
            cursor.push(seg);
            if let Ok(meta) = fs::symlink_metadata(&cursor)
                && meta.file_type().is_symlink()
            {
                return Err(PdfToCsvError::Security(format!(
                    "Symlink rejected for {field_name:?} in language.json: {raw_str:?}"
                )));
            }
        }
        if cursor.exists() {
            let canon_target = fs::canonicalize(&cursor)?;
            if !canon_target.starts_with(base) {
                return Err(PdfToCsvError::Security(format!(
                    "Unsafe path escaping pack directory for {field_name:?} in language.json: {raw_str:?}"
                )));
            }
            return Ok(Some(canon_target));
        }
        return Ok(Some(cursor));
    }

    let p = Path::new(raw_str);
    if !p.is_absolute()
        && let Some(base) = canon_base
    {
        return Ok(Some(base.join(p)));
    }
    Ok(Some(p.to_path_buf()))
}

pub(crate) fn normalize_code(raw: &str) -> String {
    raw.trim().to_ascii_lowercase().replace('-', "_")
}

pub(crate) fn is_valid_pack_code(code: &str) -> bool {
    let bytes = code.as_bytes();
    if bytes.is_empty() || bytes.len() > 48 {
        return false;
    }
    let first = bytes[0];
    if !(first.is_ascii_lowercase() || first.is_ascii_digit()) {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

/// Validate and normalize a RapidOCR `LangRec` member name (e.g. `"LATIN"`, `"CYRILLIC"`).
pub fn validate_rapidocr_lang_name(raw_name: &str) -> Result<String> {
    let normalized = raw_name.trim().to_ascii_uppercase();
    if VALID_RAPIDOCR_LANGS.contains(&normalized.as_str()) {
        Ok(normalized)
    } else {
        Err(PdfToCsvError::InvalidConfig(format!(
            "Unknown RapidOCR language {raw_name:?}. Valid LangRec values: {}.",
            VALID_RAPIDOCR_LANGS.join(", ")
        )))
    }
}

/// Return the pinned ONNX route (`PP-OCRv6`/`v5`/`v4`) for a RapidOCR `LangRec` member.
pub fn rapidocr_route_for_lang(lang_rec: &str) -> Option<RapidOcrRoute> {
    let key = lang_rec.trim().to_ascii_uppercase();
    RAPIDOCR_ROUTES
        .iter()
        .copied()
        .find(|route| route.lang_rec == key)
}

/// Return the built-in external verified ONNX model spec (e.g. Hebrew SVTRv2 INT8), if any.
pub fn external_builtin_model(code: &str) -> Option<ExternalModelSpec> {
    if normalize_code(code) == "he" {
        Some(HE_EXTERNAL_SPEC)
    } else {
        None
    }
}

struct BuiltinPackDef {
    code: &'static str,
    name: &'static str,
    aliases: &'static [&'static str],
    rapidocr_lang: Option<&'static str>,
    rec_pad_mode: RecPadMode,
    rtl: bool,
    description: &'static str,
}

const fn builtin(
    code: &'static str,
    name: &'static str,
    aliases: &'static [&'static str],
    rapidocr_lang: &'static str,
) -> BuiltinPackDef {
    BuiltinPackDef {
        code,
        name,
        aliases,
        rapidocr_lang: Some(rapidocr_lang),
        rec_pad_mode: RecPadMode::Zero,
        rtl: false,
        description: "",
    }
}

const fn builtin_rtl(
    code: &'static str,
    name: &'static str,
    aliases: &'static [&'static str],
    rapidocr_lang: &'static str,
) -> BuiltinPackDef {
    BuiltinPackDef {
        code,
        name,
        aliases,
        rapidocr_lang: Some(rapidocr_lang),
        rec_pad_mode: RecPadMode::Zero,
        rtl: true,
        description: "",
    }
}

/// Number of built-in OCR languages in [`builtin_packs`].
pub const BUILTIN_PACK_COUNT: usize = 51;

const BUILTIN_PACK_DEFS: [BuiltinPackDef; BUILTIN_PACK_COUNT] = [
    BuiltinPackDef {
        code: "en",
        name: "English",
        aliases: &["eng", "english"],
        rapidocr_lang: Some("EN"),
        rec_pad_mode: RecPadMode::Zero,
        rtl: false,
        description: "Default multilingual PP-OCRv6 model (English & Latin scripts)",
    },
    BuiltinPackDef {
        code: "latin",
        name: "Latin (Global)",
        aliases: &[
            "la", "sk", "sl", "lt", "lv", "et", "is", "sq", "bs", "eu", "gl", "ga", "cy", "mt",
            "lb", "ku", "mi", "oc", "qu", "rm", "rs_latin", "sr_latn", "sr-latn",
        ],
        rapidocr_lang: Some("LATIN"),
        rec_pad_mode: RecPadMode::Zero,
        rtl: false,
        description: "Dedicated RapidOCR LATIN (latin_PP-OCRv5) script model for explicit --lang latin & regional Latin aliases",
    },
    // Named Latin languages route to PP-OCRv6_rec_small (LangRec.EN), matching or beating
    // latin_PP-OCRv5 across all 25 named Latin fixtures with zero extra model downloads.
    builtin("de", "German", &["deu", "ger", "german"], "EN"),
    builtin("fr", "French", &["fra", "fre", "french"], "EN"),
    builtin("es", "Spanish", &["spa", "spanish"], "EN"),
    builtin("it", "Italian", &["ita", "italian"], "EN"),
    builtin("pt", "Portuguese", &["por", "portuguese"], "EN"),
    builtin("nl", "Dutch", &["nld", "dutch"], "EN"),
    builtin("pl", "Polish", &["pol", "polish"], "EN"),
    builtin("sv", "Swedish", &["swe", "swedish"], "EN"),
    builtin("da", "Danish", &["dan", "danish"], "EN"),
    builtin("fi", "Finnish", &["fin", "finnish"], "EN"),
    builtin("no", "Norwegian", &["nor", "nb", "nn", "norwegian"], "EN"),
    builtin("cs", "Czech", &["ces", "cze", "czech"], "EN"),
    builtin("hu", "Hungarian", &["hun", "hungarian"], "EN"),
    builtin("ro", "Romanian", &["ron", "romanian"], "EN"),
    builtin("tr", "Turkish", &["tur", "turkish"], "EN"),
    builtin("vi", "Vietnamese", &["vie", "vietnamese"], "EN"),
    builtin("id", "Indonesian", &["ind", "indonesian"], "EN"),
    builtin("sw", "Swahili", &["swa", "swahili"], "EN"),
    builtin(
        "tl",
        "Tagalog / Filipino",
        &["tgl", "fil", "filipino", "tagalog"],
        "EN",
    ),
    builtin("ms", "Malay", &["msa", "may", "malay"], "EN"),
    builtin("uz", "Uzbek", &["uzb", "uzbek"], "EN"),
    builtin("az", "Azerbaijani", &["aze", "azerbaijani"], "EN"),
    builtin("af", "Afrikaans", &["afr", "afrikaans"], "EN"),
    builtin("ca", "Catalan", &["cat", "catalan"], "EN"),
    builtin("hr", "Croatian", &["hrv", "croatian"], "EN"),
    BuiltinPackDef {
        code: "cyrillic",
        name: "Cyrillic",
        aliases: &[
            "mn", "abq", "ava", "che", "dar", "inh", "kbd", "lbe", "lez", "tab",
        ],
        rapidocr_lang: Some("CYRILLIC"),
        rec_pad_mode: RecPadMode::Zero,
        rtl: false,
        description: "Shared Cyrillic script model",
    },
    builtin("ru", "Russian", &["rus", "russian"], "CYRILLIC"),
    builtin("uk", "Ukrainian", &["ukr", "ukrainian"], "CYRILLIC"),
    builtin("bg", "Bulgarian", &["bul", "bulgarian"], "CYRILLIC"),
    builtin(
        "sr",
        "Serbian",
        &["srp", "serbian", "rs_cyrillic"],
        "CYRILLIC",
    ),
    builtin("be", "Belarusian", &["bel", "belarusian"], "CYRILLIC"),
    builtin("eslav", "East Slavic", &[], "ESLAV"),
    builtin_rtl(
        "ar",
        "Arabic",
        &["ara", "arabic", "ug", "uig", "uyghur"],
        "ARABIC",
    ),
    builtin_rtl(
        "fa",
        "Persian",
        &["fas", "per", "persian", "farsi"],
        "ARABIC",
    ),
    builtin_rtl("ur", "Urdu", &["urd", "urdu"], "ARABIC"),
    BuiltinPackDef {
        code: "he",
        name: "Hebrew",
        aliases: &["heb", "iw", "hebrew"],
        rapidocr_lang: None,
        rec_pad_mode: RecPadMode::White,
        rtl: true,
        description: "Hebrew + English SVTRv2 INT8 CTC ONNX model (Rivok/paddleocr-hebrew, Apache-2.0, logical RTL order)",
    },
    builtin(
        "zh",
        "Chinese (Simplified)",
        &["ch", "chi_sim", "ch_sim", "chinese"],
        "CH",
    ),
    builtin(
        "zh_tw",
        "Chinese (Traditional)",
        &["zh-tw", "ch_tra", "chinese_cht"],
        "CHINESE_CHT",
    ),
    builtin("ja", "Japanese", &["jpn", "japan", "japanese"], "JAPAN"),
    builtin("ko", "Korean", &["kor", "korean"], "KOREAN"),
    builtin("hi", "Hindi", &["hin", "hindi"], "DEVANAGARI"),
    builtin("mr", "Marathi", &["mar", "marathi"], "DEVANAGARI"),
    builtin("ne", "Nepali", &["nep", "nepali"], "DEVANAGARI"),
    BuiltinPackDef {
        code: "devanagari",
        name: "Devanagari",
        aliases: &[
            "sa", "bho", "mai", "gom", "bh", "ang", "bgc", "mah", "new", "pi", "sck",
        ],
        rapidocr_lang: Some("DEVANAGARI"),
        rec_pad_mode: RecPadMode::Zero,
        rtl: false,
        description: "Shared Devanagari script model",
    },
    builtin("th", "Thai", &["tha", "thai"], "TH"),
    builtin("el", "Greek", &["ell", "greek"], "EL"),
    builtin("ta", "Tamil", &["tamil"], "TA"),
    builtin("te", "Telugu", &["telugu"], "TE"),
    builtin("ka", "Kannada", &["kannada"], "KA"),
];

/// Return all 51 built-in OCR [`LanguagePack`] definitions in catalog order.
pub fn builtin_packs() -> Vec<LanguagePack> {
    BUILTIN_PACK_DEFS
        .iter()
        .map(|def| LanguagePack {
            code: def.code.to_owned(),
            name: def.name.to_owned(),
            aliases: def.aliases.iter().map(|s| (*s).to_owned()).collect(),
            source: LanguageSource::Builtin,
            rapidocr_lang: def.rapidocr_lang.map(str::to_owned),
            model_path: None,
            keys_path: None,
            det_model_path: None,
            rec_img_shape: None,
            rec_pad_mode: def.rec_pad_mode,
            rtl: def.rtl,
            description: def.description.to_owned(),
            pack_dir: None,
        })
        .collect()
}
