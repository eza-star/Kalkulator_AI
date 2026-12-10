"""
Modul Mesin Inferensi Fuzzy Takagi-Sugeno (Sugeno FIS Engine)
Implementasi penalaran fuzzy tipe Sugeno orde-nol (Zero-Order Sugeno):
- Konsekuen berupa nilai konstan (crisp singleton)
- Defuzzifikasi menggunakan Weighted Average Method (WAM)
- Sangat efisien secara komputasi untuk sistem kendali real-time / IoT.
"""

import time
from typing import Dict, List, Any
from .variables import FuzzyVariable, create_standard_variables
from .rules import FuzzyRule, build_expert_rules

# Definisi nilai konstanta singleton untuk setiap konsekuen linguistik Sugeno
SUGENO_SINGLETONS = {
    "urea": {
        "Rendah": 65.0,
        "Sedang": 200.0,
        "Tinggi": 330.0
    },
    "sp36": {
        "Rendah": 35.0,
        "Sedang": 100.0,
        "Tinggi": 165.0
    },
    "kcl": {
        "Rendah": 25.0,
        "Sedang": 75.0,
        "Tinggi": 125.0
    },
    "dolomite": {
        "Tidak Perlu": 0.0,
        "Dosis Ringan": 400.0,
        "Dosis Tinggi": 900.0
    }
}

class SugenoEngine:
    def __init__(self, variables: Dict[str, FuzzyVariable] = None, rules: List[FuzzyRule] = None):
        self.variables = variables if variables is not None else create_standard_variables()
        self.rules = rules if rules is not None else build_expert_rules()
        self.singletons = SUGENO_SINGLETONS

    def infer(self, input_values: Dict[str, float]) -> Dict[str, Any]:
        """
        Menjalankan penalaran Sugeno orde-nol.
        """
        start_time = time.perf_counter()

        # 1. Fuzzifikasi
        fuzzified: Dict[str, Dict[str, float]] = {}
        for var_name, var_obj in self.variables.items():
            if var_obj.var_type == "input" and var_name in input_values:
                fuzzified[var_name] = var_obj.fuzzify(input_values[var_name])

        # 2. Evaluasi Aturan
        fired_rules: List[Dict[str, Any]] = []
        # weighted_sums: {output_var: sum(w * z)}, sum_weights: {output_var: sum(w)}
        weighted_sums: Dict[str, float] = {k: 0.0 for k in self.singletons.keys()}
        sum_weights: Dict[str, float] = {k: 0.0 for k in self.singletons.keys()}

        for rule in self.rules:
            alpha = rule.evaluate_firing_strength(fuzzified)
            if alpha > 0.0001:
                fired_rules.append({
                    "id": rule.rule_id,
                    "alpha": round(alpha, 4),
                    "antecedents": rule.antecedents,
                    "consequents": rule.consequents,
                    "explanation": rule.explanation
                })
                for out_var, term in rule.consequents.items():
                    if out_var in self.singletons and term in self.singletons[out_var]:
                        z_val = self.singletons[out_var][term]
                        weighted_sums[out_var] += alpha * z_val
                        sum_weights[out_var] += alpha

        fired_rules.sort(key=lambda r: r["alpha"], reverse=True)

        # 3. Defuzzifikasi Weighted Average
        results: Dict[str, float] = {}
        for out_var in self.singletons.keys():
            if sum_weights[out_var] > 1e-6:
                crisp_val = weighted_sums[out_var] / sum_weights[out_var]
            else:
                crisp_val = 0.0
            results[out_var] = round(crisp_val, 2)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return {
            "method": "Sugeno Orde-Nol (Weighted Average)",
            "inputs": input_values,
            "outputs": results,
            "fuzzified": fuzzified,
            "fired_rules": fired_rules,
            "singletons": self.singletons,
            "execution_time_ms": round(elapsed_ms, 3)
        }
