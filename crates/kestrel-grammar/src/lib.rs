//! kestrel-grammar: DFA-based token selection and validation.
//! # Purpose
//! Deterministic finite automata for constrained token generation and grammar-aided decoding.

use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DFAState {
    pub id: usize,
    pub is_final: bool,
    pub output: Option<String>,
    pub transitions: HashMap<u8, usize>,
}

impl DFAState {
    pub fn new(id: usize, is_final: bool, output: Option<String>) -> Self {
        DFAState {
            id,
            is_final,
            output,
            transitions: HashMap::new(),
        }
    }

    pub fn add_transition(&mut self, symbol: u8, target: usize) {
        self.transitions.insert(symbol, target);
    }

    pub fn get_transition(&self, symbol: u8) -> Option<usize> {
        self.transitions.get(&symbol).copied()
    }

    pub fn is_accepting(&self) -> bool {
        self.is_final
    }

    pub fn get_output(&self) -> Option<&str> {
        self.output.as_deref()
    }
}

#[derive(Debug, Clone)]
pub struct DFA {
    start_state: usize,
    states: HashMap<usize, DFAState>,
    current_state: usize,
    has_final_state: bool,
}

impl DFA {
    pub fn new() -> Self {
        let mut states = HashMap::new();
        let start = DFAState::new(0, false, None);
        states.insert(0, start);
        
        DFA {
            start_state: 0,
            states,
            current_state: 0,
            has_final_state: false,
        }
    }

    pub fn add_state(&mut self, state: DFAState) {
        self.states.insert(state.id, state.clone());
        if state.is_final {
            self.has_final_state = true;
        }
        if self.current_state == 0 && self.states.len() == 1 {
            self.current_state = state.id;
        }
    }

    pub fn transition(&mut self, symbol: u8) -> bool {
        if let Some(state) = self.states.get(&self.current_state) {
            if let Some(target) = state.get_transition(symbol) {
                self.current_state = target;
                self.has_final_state = self.states.get(&target).map_or(false, |s| s.is_final);
                true
            } else {
                self.has_final_state = false;
                false
            }
        } else {
            self.has_final_state = false;
            false
        }
    }

    pub fn is_accepting(&self) -> bool {
        self.has_final_state
    }

    pub fn get_output(&self) -> Option<&str> {
        self.states.get(&self.current_state).and_then(|s| s.get_output())
    }

    pub fn reset(&mut self) {
        self.current_state = self.start_state;
        self.has_final_state = self.states.get(&self.start_state).map_or(false, |s| s.is_final);
    }

    pub fn accepts(&self, input: &[u8]) -> bool {
        let mut dfa = self.clone();
        for &symbol in input {
            dfa.transition(symbol);
        }
        dfa.is_accepting()
    }
}

#[derive(Debug)]
pub enum DFAError {
    InvalidTransition(String),
    StateNotFound(usize),
    NonAcceptingState,
}

impl std::fmt::Display for DFAError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DFAError::InvalidTransition(msg) => write!(f, "Invalid DFA transition: {}", msg),
            DFAError::StateNotFound(id) => write!(f, "DFA state not found: {}", id),
            DFAError::NonAcceptingState => write!(f, "Input did not lead to an accepting state"),
        }
    }
}

impl std::error::Error for DFAError {}

#[derive(Debug, Clone)]
pub struct GrammarRule {
    pub name: String,
    pub dfa: DFA,
    pub active: bool,
}

impl GrammarRule {
    pub fn new(name: String, dfa: DFA) -> Self {
        GrammarRule {
            name,
            dfa,
            active: true,
        }
    }

    pub fn apply(&self, input: &[u8]) -> Option<&str> {
        if self.active {
            self.dfa.accepts(input);
            self.dfa.get_output()
        } else {
            None
        }
    }

    pub fn set_active(&mut self, active: bool) {
        self.active = active;
    }
}