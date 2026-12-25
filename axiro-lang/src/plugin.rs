use std::collections::HashMap;
use crate::bytecode::Value;

pub type NativeFn = fn(&[Value]) -> Result<Value, String>;

pub trait AxiroLibrary {
    fn name(&self) -> &'static str;
    fn register(&self, registry: &mut LibraryRegistry);
}

pub struct LibraryRegistry {
    functions: HashMap<String, NativeFn>,
    /// Bentuk kedua sebuah nama: `margins(G)` untuk sistem, `margins(num, den)` untuk koefisien
    second: HashMap<String, NativeFn>,
}

impl LibraryRegistry {
    pub fn new() -> Self {
        Self { functions: HashMap::new(), second: HashMap::new() }
    }

    pub fn register_fn(&mut self, name: &str, func: NativeFn) {
        self.functions.insert(name.to_string(), func);
    }

    pub fn load_library<L: AxiroLibrary>(&mut self, lib: L) {
        lib.register(self);
    }

    /// Simpan fungsi yang sekarang terdaftar sebagai bentuk kedua sebelum namanya didaftarkan lagi.
    pub fn keep(&mut self, names: &[&str]) { for n in names { if let Some(f) = self.functions.get(*n) { self.second.insert(n.to_string(), *f); } } }

    pub fn call(&self, name: &str, args: &[Value]) -> Result<Value, String> {
        let f = self.functions.get(name)
            .ok_or_else(|| format!("Fungsi library '{}' tidak terdaftar", name))?;
        if let Some(g) = self.second.get(name) {
            if matches!(args.first(), Some(Value::Record(_) | Value::Str(_))) { return g(args); }
            return match crate::guard::check(name, args)? { Some(a) => f(&a), None => f(args) }.or_else(|e| g(args).map_err(|_| e));
        }
        // transpose([1, 2, 3]) adalah vektor baris
        if name == "transpose" && matches!(args, [Value::List(_)]) { return f(&[crate::autodiff::column(args[0].clone())]); }
        match crate::guard::check(name, args)? { Some(a) => f(&a), None => f(args) }
    }

    pub fn contains(&self, name: &str) -> bool {
        self.functions.contains_key(crate::front::canonical(name))
    }
}
