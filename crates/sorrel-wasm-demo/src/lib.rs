//! Portable curation sandbox and its JSON boundary for the landing page.

mod engine;
pub use engine::DemoEngine;

#[cfg(target_arch = "wasm32")]
mod wasm {
    use super::DemoEngine;
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    pub struct SorrelDemo(DemoEngine);

    #[wasm_bindgen]
    impl SorrelDemo {
        #[wasm_bindgen(constructor)]
        pub fn new() -> Result<SorrelDemo, JsError> {
            DemoEngine::new().map(Self).map_err(|e| JsError::new(&e))
        }

        pub fn snapshot(&self) -> Result<String, JsError> {
            self.0
                .snapshot()
                .map(|state| state.to_string())
                .map_err(|e| JsError::new(&e))
        }

        pub fn act(&mut self, action: &str) -> Result<(), JsError> {
            self.0.act(action).map_err(|e| JsError::new(&e))
        }
    }
}
