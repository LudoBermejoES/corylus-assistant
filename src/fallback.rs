//! Rule/retrieval-based fallback assistant engine.
//!
//! When the LLM path is unavailable this module answers help questions by
//! scoring a bundled corpus with a simple BM25-style scorer, and drives
//! guided conversational flows (compile, binder, new project) via a small FSM.
//!
//! The corpus is compiled into the binary via `include_str!` so the fallback
//! works fully offline with zero downloads.

use serde::Deserialize;

use crate::actions::ProposedAction;

// ── Corpus ─────────────────────────────────────────────────────────────────

const CORPUS_JSON: &str =
    include_str!("../../../app/assets/assistant-help-corpus.json");

#[derive(Debug, Deserialize)]
struct CorpusEntry {
    question: String,
    answer: String,
    answer_es: Option<String>,
    intent: String,
    tags: Vec<String>,
}

// ── Public types ────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct FallbackResponse {
    pub text: String,
    pub source: &'static str,
    /// When a turn resolves to an action, this carries the proposed action.
    pub action: Option<ProposedAction>,
}

impl FallbackResponse {
    fn fallback(text: impl Into<String>) -> Self {
        Self { text: text.into(), source: "fallback", action: None }
    }

    fn action(action: ProposedAction, text: impl Into<String>) -> Self {
        Self { text: text.into(), source: "fallback", action: Some(action) }
    }
}

/// FSM state for a single guided conversational flow.
#[derive(Debug, Clone)]
pub struct FsmState {
    pub flow: FsmFlow,
    pub step: usize,
    /// Slot values collected so far (e.g. format, scope).
    pub slots: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FsmFlow {
    Compile,
    Binder,
    NewProject,
}

// ── BM25 engine ────────────────────────────────────────────────────────────

pub struct FallbackEngine {
    entries: Vec<CorpusEntry>,
}

impl Default for FallbackEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl FallbackEngine {
    pub fn new() -> Self {
        let entries: Vec<CorpusEntry> =
            serde_json::from_str(CORPUS_JSON).unwrap_or_default();
        Self { entries }
    }

    /// Query the corpus and return the best matching response.
    /// `lang` is `"es"` for Spanish, anything else for English.
    pub fn query(&self, text: &str, lang: &str) -> FallbackResponse {
        let query_terms = tokenize(text);
        if query_terms.is_empty() {
            return self.unknown_response(lang);
        }

        let mut best_score = 0.0f32;
        let mut best_idx = usize::MAX;

        for (i, entry) in self.entries.iter().enumerate() {
            let score = bm25_score(&query_terms, entry);
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }

        const THRESHOLD: f32 = 0.10;
        if best_score < THRESHOLD || best_idx == usize::MAX {
            return self.unknown_response(lang);
        }

        let entry = &self.entries[best_idx];
        let text = if lang == "es" {
            entry.answer_es.as_deref().unwrap_or(&entry.answer)
        } else {
            &entry.answer
        };

        FallbackResponse::fallback(text)
    }

    /// Advance the FSM by one turn. Returns the next prompt or the final answer.
    pub fn advance_fsm(
        &self,
        state: &mut Option<FsmState>,
        input: &str,
        lang: &str,
    ) -> Option<FallbackResponse> {
        // Cancel escape hatch
        let lower = input.to_lowercase();
        if matches!(
            lower.trim(),
            "cancel" | "never mind" | "nevermind" | "exit" | "quit"
                | "cancelar" | "salir" | "olvidar"
        ) {
            *state = None;
            let msg = if lang == "es" {
                "De acuerdo, volvemos al modo de preguntas abiertas."
            } else {
                "Sure, back to open Q&A mode."
            };
            return Some(FallbackResponse::fallback(msg));
        }

        let s = state.as_mut()?;
        match s.flow {
            FsmFlow::Compile => self.advance_compile(s, input, lang),
            FsmFlow::Binder => self.advance_binder(s, input, lang),
            FsmFlow::NewProject => self.advance_new_project(s, input, lang),
        }
    }

    fn advance_compile(
        &self,
        s: &mut FsmState,
        input: &str,
        lang: &str,
    ) -> Option<FallbackResponse> {
        match s.step {
            0 => {
                s.slots.push(input.to_string());
                s.step = 1;
                let msg = if lang == "es" {
                    "¿Quieres compilar todo el proyecto o solo el documento actual?"
                } else {
                    "Do you want to compile the whole project or just the current document?"
                };
                Some(FallbackResponse::fallback(msg))
            }
            1 => {
                s.slots.push(input.to_string());
                let fmt = s.slots.first().cloned().unwrap_or_default();
                let scope = s.slots.get(1).cloned().unwrap_or_default();
                let text = if lang == "es" {
                    format!(
                        "Abriendo Exportar con el formato {fmt} ({scope}) preseleccionado."
                    )
                } else {
                    format!(
                        "Opening Export with {fmt} ({scope}) pre-filled."
                    )
                };
                let action = FallbackEngine::compile_slots_to_action(&fmt, &scope);
                let mut resp = FallbackResponse::fallback(text);
                resp.action = Some(action);
                Some(resp)
            }
            _ => None,
        }
    }

    fn advance_binder(
        &self,
        s: &mut FsmState,
        input: &str,
        lang: &str,
    ) -> Option<FallbackResponse> {
        match s.step {
            0 => {
                s.slots.push(input.to_string());
                s.step = 1;
                let resp = self.query(input, lang);
                Some(resp)
            }
            _ => None,
        }
    }

    fn advance_new_project(
        &self,
        s: &mut FsmState,
        input: &str,
        lang: &str,
    ) -> Option<FallbackResponse> {
        match s.step {
            0 => {
                s.slots.push(input.to_string());
                s.step = 1;
                let msg = if lang == "es" {
                    "¿Dónde quieres guardar el proyecto? (ruta o descripción)"
                } else {
                    "Where would you like to save the project? (path or description)"
                };
                Some(FallbackResponse::fallback(msg))
            }
            1 => {
                s.slots.push(input.to_string());
                let name = s.slots.first().cloned().unwrap_or_default();
                let text = if lang == "es" {
                    format!(
                        "Para crear el proyecto '{name}': ve a la pantalla de inicio \
                        → haz clic en 'Nuevo proyecto' → introduce el nombre → elige la ubicación \
                        → haz clic en Crear."
                    )
                } else {
                    format!(
                        "To create project '{name}': go to the Home screen \
                        → click 'New Project' → enter the name → choose the location \
                        → click Create."
                    )
                };
                Some(FallbackResponse::fallback(text))
            }
            _ => None,
        }
    }

    fn unknown_response(&self, lang: &str) -> FallbackResponse {
        let text = if lang == "es" {
            "No estoy seguro de cómo responder a eso. Prueba preguntando sobre \
            compilar, la carpeta de documentos, el corrector ortográfico, la \
            gramática o el asistente IA. También puedes revisar la documentación \
            de Corylus para más ayuda."
        } else {
            "I'm not sure how to answer that. Try asking about compiling, \
            the document binder, spellcheck, grammar, or the AI assistant. \
            You can also check the Corylus documentation for more help."
        };
        FallbackResponse::fallback(text)
    }

    /// Detect intent from user input to decide if an FSM flow should start.
    /// Returns the flow and a first-step prompt if a flow is detected.
    pub fn detect_flow(&self, text: &str, lang: &str) -> Option<(FsmFlow, FallbackResponse)> {
        let lower = text.to_lowercase();

        // compile_kw must NOT appear in action intent signals so there's no overlap.
        // The action detector runs first; only if no action is detected do we enter the FSM.
        let compile_kw = ["compil", "export", "pdf", "epub", "docx", "microsoft word", " .docx"];
        let binder_kw = ["binder", "carpeta", "folder"];
        let project_kw = ["new project", "nuevo proyecto", "create project", "crear proyecto"];

        if compile_kw.iter().any(|kw| lower.contains(kw)) {
            let prompt = if lang == "es" {
                "Claro, te ayudo a compilar. ¿Qué formato necesitas? (PDF, EPUB, DOCX…)"
            } else {
                "Sure, let me help you compile. What format do you need? (PDF, EPUB, DOCX…)"
            };
            return Some((FsmFlow::Compile, FallbackResponse::fallback(prompt)));
        }

        if project_kw.iter().any(|kw| lower.contains(kw)) {
            let prompt = if lang == "es" {
                "Vamos a crear un nuevo proyecto. ¿Cómo se llamará?"
            } else {
                "Let's create a new project. What will it be called?"
            };
            return Some((FsmFlow::NewProject, FallbackResponse::fallback(prompt)));
        }

        if binder_kw.iter().any(|kw| lower.contains(kw)) {
            let prompt = if lang == "es" {
                "Claro. ¿Qué necesitas hacer con los documentos o la carpeta?"
            } else {
                "Sure. What do you need to do with documents or the binder?"
            };
            return Some((FsmFlow::Binder, FallbackResponse::fallback(prompt)));
        }

        None
    }

    /// Detect if the user message expresses intent to perform a recognized **action**.
    ///
    /// Returns a `FallbackResponse` carrying a `ProposedAction` when an action is
    /// detected, or `None` when the message is plain Q&A (no action intent).
    ///
    /// Action detection runs BEFORE `detect_flow` / FSM so that "compile" and similar
    /// keywords go to the action path when the mascot is active.
    pub fn detect_action(&self, text: &str, lang: &str) -> Option<FallbackResponse> {
        use crate::actions::ACTION_CATALOG;

        let lower = text.to_lowercase();

        // Extract an optional compile-format hint from the message.
        fn extract_format(lower: &str) -> Option<String> {
            for fmt in &["pdf", "epub", "docx"] {
                if lower.contains(fmt) {
                    return Some(fmt.to_uppercase());
                }
            }
            None
        }

        // Extract an optional settings-category hint from the message.
        // Maps obvious phrasings to the same category ids `ui.openSettingsCategory` uses.
        fn extract_settings_category(lower: &str) -> Option<String> {
            const MAPPINGS: &[(&[&str], &str)] = &[
                (&["ambient sound", "sonido ambiental", "sonidos ambientales"], "ambientSounds"),
                (&["appearance", "apariencia", "theme", "tema"], "appearance"),
            ];
            for (keywords, category) in MAPPINGS {
                if keywords.iter().any(|kw| lower.contains(kw)) {
                    return Some((*category).to_string());
                }
            }
            None
        }

        for entry in ACTION_CATALOG {
            if entry.intent_signals.iter().any(|sig| lower.contains(sig)) {
                let summary = if lang == "es" { entry.summary_es } else { entry.summary };

                // Build args from context collected in the message.
                let args = if entry.name == "open_compile_panel" {
                    let fmt = extract_format(&lower);
                    serde_json::json!({ "format": fmt })
                } else if entry.name == "open_settings" {
                    let category = extract_settings_category(&lower);
                    serde_json::json!({ "category": category })
                } else {
                    serde_json::Value::Object(Default::default())
                };

                let action = ProposedAction {
                    name: entry.name.to_string(),
                    args,
                    write: entry.write,
                    summary: summary.to_string(),
                };

                // `summary` is already the language-correct string (selected above
                // from `entry.summary`/`entry.summary_es`), so no further branch on
                // `lang` is needed here.
                return Some(FallbackResponse::action(action, summary.to_string()));
            }
        }

        None
    }

    /// Map compile FSM slots (collected during a guided flow) into a `ProposedAction`.
    /// Called at the end of the compile FSM so the caller can return an action
    /// instead of (or in addition to) instruction text.
    pub fn compile_slots_to_action(fmt: &str, _scope: &str) -> ProposedAction {
        ProposedAction {
            name: "open_compile_panel".to_string(),
            args: serde_json::json!({ "format": fmt.to_uppercase() }),
            write: false,
            summary: format!("Open Export ({})", fmt.to_uppercase()),
        }
    }
}

// ── BM25-style scoring ──────────────────────────────────────────────────────

fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() > 1)
        .map(String::from)
        .collect()
}

fn bm25_score(query_terms: &[String], entry: &CorpusEntry) -> f32 {
    // Build document from question + tags (indexed fields)
    let doc = format!("{} {}", entry.question, entry.tags.join(" "));
    let doc_terms = tokenize(&doc);
    let doc_len = doc_terms.len() as f32;
    let avg_len = 12.0_f32; // rough average, fixed for simplicity

    const K1: f32 = 1.2;
    const B: f32 = 0.75;

    let mut score = 0.0f32;
    for qt in query_terms {
        let tf = doc_terms.iter().filter(|t| t.as_str() == qt.as_str()).count() as f32;
        if tf == 0.0 { continue; }
        // Simplified IDF (assume moderate doc frequency)
        let idf = 1.0_f32;
        let tf_norm = (tf * (K1 + 1.0)) / (tf + K1 * (1.0 - B + B * doc_len / avg_len));
        score += idf * tf_norm;
    }

    // Small boost for intent tag matches (makes corpus more predictable)
    let intent_terms = tokenize(&entry.intent);
    for qt in query_terms {
        if intent_terms.contains(qt) {
            score += 0.5;
        }
    }

    score
}

// ── Language detection (best-effort) ────────────────────────────────────────

/// Guess the language of a query: returns `"es"` for Spanish, `"en"` otherwise.
pub fn detect_lang(text: &str) -> &'static str {
    let lower = text.to_lowercase();
    // Whole words: "que" is also in "question".
    const WORDS: [&str; 26] = [
        "cómo", "como", "qué", "que", "cuál", "cual", "dónde", "donde", "hola", "gracias", "el", "los", "las", "una",
        "del", "por", "para", "mi", "puedo", "quiero", "necesito", "tengo", "hacer", "crear", "abrir", "guardar",
    ];
    // Also with something after them: "exportarlo".
    const STARTS: [&str; 4] = ["compilar", "exportar", "instalar", "activar"];
    let spanish = |word: &str| WORDS.contains(&word) || STARTS.iter().any(|it| word.starts_with(it));
    if lower.contains(['¿', '¡', 'á', 'é', 'í', 'ó', 'ú', 'ñ']) || lower.split(|c: char| !c.is_alphabetic()).any(spanish) {
        "es"
    } else {
        "en"
    }
}

// ── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bm25_returns_best_match() {
        let engine = FallbackEngine::new();
        let resp = engine.query("How do I compile my project to PDF", "en");
        assert_eq!(resp.source, "fallback");
        assert!(!resp.text.is_empty());
        // Should mention compile or PDF
        let lower = resp.text.to_lowercase();
        assert!(lower.contains("compile") || lower.contains("pdf") || lower.contains("panel"));
    }

    #[test]
    fn bm25_spanish_query_returns_spanish_answer() {
        let engine = FallbackEngine::new();
        let resp = engine.query("¿Cómo compilo mi proyecto en PDF?", "es");
        assert_eq!(resp.source, "fallback");
        // Spanish answer should exist and mention compile-related terms in Spanish
        assert!(!resp.text.is_empty());
    }

    #[test]
    fn below_threshold_returns_sentinel() {
        let engine = FallbackEngine::new();
        let resp = engine.query("xyzzy frobozz plugh", "en");
        assert_eq!(resp.source, "fallback");
        assert!(resp.text.contains("not sure") || resp.text.contains("documentation"));
    }

    #[test]
    fn below_threshold_spanish_returns_spanish_sentinel() {
        let engine = FallbackEngine::new();
        let resp = engine.query("xyzzy frobozz", "es");
        assert!(resp.text.contains("seguro") || resp.text.contains("documentación"));
    }

    #[test]
    fn fsm_cancel_resets_state() {
        let engine = FallbackEngine::new();
        let mut state = Some(FsmState {
            flow: FsmFlow::Compile,
            step: 0,
            slots: vec![],
        });
        let resp = engine.advance_fsm(&mut state, "cancel", "en");
        assert!(state.is_none());
        assert!(resp.is_some());
    }

    #[test]
    fn fsm_cancel_spanish() {
        let engine = FallbackEngine::new();
        let mut state = Some(FsmState {
            flow: FsmFlow::NewProject,
            step: 0,
            slots: vec![],
        });
        let resp = engine.advance_fsm(&mut state, "cancelar", "es");
        assert!(state.is_none());
        let text = resp.unwrap().text;
        assert!(text.contains("volvemos") || text.contains("abiertas"));
    }

    #[test]
    fn detect_lang_spanish() {
        assert_eq!(detect_lang("¿Cómo compilo mi proyecto?"), "es");
        assert_eq!(detect_lang("cómo hago esto"), "es");
        assert_eq!(detect_lang("quiero crear un proyecto"), "es");
        assert_eq!(detect_lang("Hola"), "es");
    }

    #[test]
    fn detect_lang_english() {
        assert_eq!(detect_lang("How do I compile my project?"), "en");
        assert_eq!(detect_lang("install the assistant"), "en");
        assert_eq!(detect_lang("One question about my book"), "en");
    }

    #[test]
    fn detect_flow_compile() {
        let engine = FallbackEngine::new();
        let result = engine.detect_flow("how do I export to PDF", "en");
        assert!(result.is_some());
        let (flow, _) = result.unwrap();
        assert_eq!(flow, FsmFlow::Compile);
    }

    // ── Action detection tests ────────────────────────────────────────────────

    #[test]
    fn detect_action_word_count() {
        let engine = FallbackEngine::new();
        let resp = engine.detect_action("count my words", "en").unwrap();
        let action = resp.action.unwrap();
        assert_eq!(action.name, "word_count");
        assert!(!action.write);
    }

    #[test]
    fn detect_action_word_count_es() {
        let engine = FallbackEngine::new();
        let resp = engine.detect_action("cuántas palabras tengo", "es").unwrap();
        let action = resp.action.unwrap();
        assert_eq!(action.name, "word_count");
    }

    // Regression test: `detect_action`'s response text used to be built with a
    // dead `if lang == "es" { summary } else { summary }` branch (both arms
    // identical — the language selection had already happened earlier when
    // `summary` was picked from `entry.summary`/`entry.summary_es`). Assert the
    // returned text is still correctly localized in both languages after
    // simplifying that to a direct `summary.to_string()`.
    #[test]
    fn detect_action_response_text_is_localized_per_language() {
        let engine = FallbackEngine::new();
        let resp_en = engine.detect_action("count my words", "en").unwrap();
        let resp_es = engine.detect_action("cuántas palabras tengo", "es").unwrap();
        assert!(!resp_en.text.is_empty());
        assert!(!resp_es.text.is_empty());
        assert_ne!(resp_en.text, resp_es.text, "en/es action summaries should differ");
        // The response text must match the action's own summary field.
        assert_eq!(resp_en.text, resp_en.action.as_ref().unwrap().summary);
        assert_eq!(resp_es.text, resp_es.action.as_ref().unwrap().summary);
    }

    #[test]
    fn detect_action_snapshot() {
        let engine = FallbackEngine::new();
        let resp = engine.detect_action("create a snapshot", "en").unwrap();
        let action = resp.action.unwrap();
        assert_eq!(action.name, "create_snapshot");
        assert!(action.write);
    }

    #[test]
    fn detect_action_compile_panel() {
        let engine = FallbackEngine::new();
        let resp = engine.detect_action("compile to PDF", "en").unwrap();
        let action = resp.action.unwrap();
        assert_eq!(action.name, "open_compile_panel");
        assert!(!action.write); // navigation, not headless export
        let fmt = action.args.get("format").and_then(|v| v.as_str());
        assert_eq!(fmt, Some("PDF"));
    }

    #[test]
    fn detect_action_stats_panel() {
        let engine = FallbackEngine::new();
        let resp = engine.detect_action("show statistics", "en").unwrap();
        let action = resp.action.unwrap();
        assert_eq!(action.name, "open_statistics_panel");
    }

    #[test]
    fn no_action_for_plain_question() {
        let engine = FallbackEngine::new();
        let resp = engine.detect_action("how do I change the font?", "en");
        assert!(resp.is_none());
    }

    #[test]
    fn no_action_for_word_in_plain_sentence() {
        // "word" alone (as in "I want to change my word choice") must NOT trigger compile.
        let engine = FallbackEngine::new();
        let resp = engine.detect_action("I want to improve my word choice", "en");
        // Should either be None or at most word_count — never open_compile_panel.
        if let Some(r) = resp {
            let name = r.action.unwrap().name;
            assert_ne!(name, "open_compile_panel",
                "plain 'word' must not trigger compile");
        }
    }

    #[test]
    fn detect_action_word_count_phrase() {
        // "how many words" is a specific enough phrase.
        let engine = FallbackEngine::new();
        let resp = engine.detect_action("how many words do I have so far", "en").unwrap();
        assert_eq!(resp.action.unwrap().name, "word_count");
    }

    // ── v2 action detection tests ─────────────────────────────────────────────

    #[test]
    fn detect_action_ambient_play() {
        let engine = FallbackEngine::new();
        let resp = engine.detect_action("play my sounds", "en").unwrap();
        let action = resp.action.unwrap();
        assert_eq!(action.name, "ambient_sounds_play");
        assert!(action.write);
    }

    #[test]
    fn detect_action_ambient_play_es() {
        let engine = FallbackEngine::new();
        let resp = engine.detect_action("pon la lluvia", "es").unwrap();
        assert_eq!(resp.action.unwrap().name, "ambient_sounds_play");
    }

    #[test]
    fn detect_action_ambient_stop() {
        let engine = FallbackEngine::new();
        let resp = engine.detect_action("stop the ambient sounds", "en").unwrap();
        let action = resp.action.unwrap();
        assert_eq!(action.name, "ambient_sounds_stop");
        assert!(action.write);
    }

    #[test]
    fn detect_action_ambient_stop_es() {
        let engine = FallbackEngine::new();
        let resp = engine.detect_action("para el sonido", "es").unwrap();
        assert_eq!(resp.action.unwrap().name, "ambient_sounds_stop");
    }

    #[test]
    fn detect_action_open_ambient_mixer() {
        let engine = FallbackEngine::new();
        let resp = engine.detect_action("open the mixer", "en").unwrap();
        let action = resp.action.unwrap();
        assert_eq!(action.name, "open_ambient_mixer");
        assert!(!action.write);
    }

    #[test]
    fn detect_action_toggle_distraction_free() {
        let engine = FallbackEngine::new();
        let resp = engine.detect_action("go distraction free", "en").unwrap();
        let action = resp.action.unwrap();
        assert_eq!(action.name, "toggle_distraction_free");
        assert!(action.write);
    }

    #[test]
    fn detect_action_toggle_distraction_free_es() {
        let engine = FallbackEngine::new();
        let resp = engine.detect_action("modo sin distracciones", "es").unwrap();
        assert_eq!(resp.action.unwrap().name, "toggle_distraction_free");
    }

    #[test]
    fn detect_action_open_settings() {
        let engine = FallbackEngine::new();
        let resp = engine.detect_action("open settings", "en").unwrap();
        let action = resp.action.unwrap();
        assert_eq!(action.name, "open_settings");
        assert!(!action.write);
        assert_eq!(action.args.get("category").and_then(|v| v.as_str()), None);
    }

    #[test]
    fn detect_action_open_settings_with_category() {
        let engine = FallbackEngine::new();
        let resp = engine.detect_action("open ambient sound settings", "en").unwrap();
        let action = resp.action.unwrap();
        assert_eq!(action.name, "open_settings");
        assert_eq!(
            action.args.get("category").and_then(|v| v.as_str()),
            Some("ambientSounds")
        );
    }

    #[test]
    fn no_action_collision_bare_play_open_stop() {
        // Bare "play"/"open"/"stop" must not accidentally resolve to the new
        // qualifier-required actions.
        let engine = FallbackEngine::new();
        assert!(engine.detect_action("I want to play with my characters", "en").is_none());
        assert!(engine.detect_action("stop being so hard on yourself", "en").is_none());
        // "open" alone is too broad — only qualified phrases like "open settings"/
        // "open the mixer"/"open compile" should match; a generic sentence with
        // "open" must not resolve to an action.
        let resp = engine.detect_action("I left the door open", "en");
        assert!(resp.is_none());
    }

    #[test]
    fn existing_actions_unaffected_by_new_catalog_entries() {
        // Regression guard: adding the v2 actions must not steal turns from v1.
        let engine = FallbackEngine::new();
        assert_eq!(
            engine.detect_action("count my words", "en").unwrap().action.unwrap().name,
            "word_count"
        );
        assert_eq!(
            engine.detect_action("create a snapshot", "en").unwrap().action.unwrap().name,
            "create_snapshot"
        );
        assert_eq!(
            engine.detect_action("compile to PDF", "en").unwrap().action.unwrap().name,
            "open_compile_panel"
        );
        assert_eq!(
            engine.detect_action("show statistics", "en").unwrap().action.unwrap().name,
            "open_statistics_panel"
        );
    }
}
