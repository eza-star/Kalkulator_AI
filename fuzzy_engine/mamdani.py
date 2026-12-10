"""
Modul Mesin Inferensi Fuzzy Mamdani (Mamdani FIS Engine)
Implementasi penalaran berbasis aturan:
- Evaluasi derajat keanggotaan (Fuzzifikasi)
- Implikasi MIN (Mamdani Minimum)
- Agregasi MAX (Mamdani Maximum)
- Defuzzifikasi Centroid (Center of Gravity / COG) & Bisector & MOM
- Traceability komprehensif untuk Explainable AI (XAI)
"""

import time
from typing import Dict, List, Any, Tuple
from .variables import FuzzyVariable, create_standard_variables
from .rules import FuzzyRule, build_expert_rules

class MamdaniEngine:
    def __init__(self, variables: Dict[str, FuzzyVariable] = None, rules: List[FuzzyRule] = None):
        self.variables = variables if variables is not None else create_standard_variables()
        self.rules = rules if rules is not None else build_expert_rules()

    def infer(self, input_values: Dict[str, float], defuzz_method: str = "centroid", 
              discretization_points: int = 200) -> Dict[str, Any]:
        """
        Menjalankan pipeline penalaran Fuzzy Mamdani secara penuh.
        
        Args:
            input_values: Dictionary nilai input tegas (misal: {'ph': 6.2, 'moisture': 75.0, ...})
            defuzz_method: 'centroid', 'bisector', atau 'mom'
            discretization_points: Jumlah titik integrasi numerik untuk defuzzifikasi
            
        Returns:
            Dictionary hasil inferensi lengkap beserta jejak penalaran (trace).
        """
        start_time = time.perf_counter()

        # 1. Tahap Fuzzifikasi
        fuzzified: Dict[str, Dict[str, float]] = {}
        for var_name, var_obj in self.variables.items():
            if var_obj.var_type == "input" and var_name in input_values:
                fuzzified[var_name] = var_obj.fuzzify(input_values[var_name])

        # 2. Evaluasi Aturan & Implikasi Min
        fired_rules: List[Dict[str, Any]] = []
        # output_aggregates: {output_var: [(consequent_term, alpha, rule_id)]}
        output_rule_activations: Dict[str, List[Tuple[str, float, str]]] = {
            var_name: [] for var_name, var_obj in self.variables.items() if var_obj.var_type == "output"
        }

        for rule in self.rules:
            alpha = rule.evaluate_firing_strength(fuzzified)
            if alpha > 0.0001:  # Aturan aktif / menembak
                fired_rules.append({
                    "id": rule.rule_id,
                    "alpha": round(alpha, 4),
                    "antecedents": rule.antecedents,
                    "consequents": rule.consequents,
                    "explanation": rule.explanation
                })
                for out_var, term in rule.consequents.items():
                    if out_var in output_rule_activations:
                        output_rule_activations[out_var].append((term, alpha, rule.rule_id))

        # Urutkan fired rules berdasarkan kekuatan tembakan (alpha) descending
        fired_rules.sort(key=lambda r: r["alpha"], reverse=True)

        # 3. Agregasi MAX & 4. Defuzzifikasi untuk setiap output
        results: Dict[str, float] = {}
        aggregation_curves: Dict[str, List[Dict[str, float]]] = {}
        defuzz_details: Dict[str, Any] = {}

        for out_var_name, activations in output_rule_activations.items():
            out_var = self.variables[out_var_name]
            y_min = out_var.min_val
            y_max = out_var.max_val
            step = (y_max - y_min) / (discretization_points - 1)

            # Hitung kurva agregasi mu_agg(y) = max_i( min(alpha_i, mu_i(y)) )
            y_vals = [y_min + i * step for i in range(discretization_points)]
            mu_agg_vals = []

            for y in y_vals:
                mu_at_y = 0.0
                for term, alpha, _ in activations:
                    if term in out_var.membership_functions:
                        mf = out_var.membership_functions[term]
                        # Implikasi Mamdani (MIN)
                        clipped_mu = min(alpha, mf.calculate(y))
                        # Agregasi Mamdani (MAX)
                        if clipped_mu > mu_at_y:
                            mu_at_y = clipped_mu
                mu_agg_vals.append(mu_at_y)

            # Defuzzifikasi
            crisp_out, details = self._defuzzify(y_vals, mu_agg_vals, defuzz_method, y_min, y_max)
            results[out_var_name] = round(crisp_out, 2)
            defuzz_details[out_var_name] = details

            # Simpan kurva agregasi untuk visualisasi chart
            aggregation_curves[out_var_name] = [
                {"x": round(y_vals[i], 2), "y": round(mu_agg_vals[i], 4)} 
                for i in range(discretization_points)
            ]

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return {
            "method": f"Mamdani ({defuzz_method.capitalize()})",
            "inputs": input_values,
            "outputs": results,
            "fuzzified": fuzzified,
            "fired_rules": fired_rules,
            "aggregation_curves": aggregation_curves,
            "defuzz_details": defuzz_details,
            "execution_time_ms": round(elapsed_ms, 3)
        }

    def _defuzzify(self, y_vals: List[float], mu_vals: List[float], 
                   method: str, y_min: float, y_max: float) -> Tuple[float, Dict[str, Any]]:
        """Menghitung nilai tegas dari kurva agregasi."""
        sum_mu = sum(mu_vals)

        # Fallback jika tidak ada aturan yang aktif
        if sum_mu <= 1e-6:
            default_val = (y_min + y_max) / 2.0
            return default_val, {"method": method, "status": "default_midpoint", "area": 0.0}

        if method == "centroid":
            # Center of Gravity / Centroid: sum(y * mu) / sum(mu)
            sum_y_mu = sum(y * mu for y, mu in zip(y_vals, mu_vals))
            centroid = sum_y_mu / sum_mu
            return centroid, {"method": "centroid", "area": round(sum_mu, 4)}

        elif method == "bisector":
            # Bisector: membagi luas area kurva menjadi dua bagian yang sama persis
            half_area = sum_mu / 2.0
            cumulative_area = 0.0
            bisector_val = y_vals[0]
            for y, mu in zip(y_vals, mu_vals):
                cumulative_area += mu
                if cumulative_area >= half_area:
                    bisector_val = y
                    break
            return bisector_val, {"method": "bisector", "half_area": round(half_area, 4)}

        elif method == "mom":
            # Mean of Maximum: rata-rata titik y yang memiliki mu maksimum
            max_mu = max(mu_vals)
            max_y_candidates = [y for y, mu in zip(y_vals, mu_vals) if abs(mu - max_mu) < 1e-5]
            mom_val = sum(max_y_candidates) / len(max_y_candidates) if max_y_candidates else (y_min + y_max) / 2.0
            return mom_val, {"method": "mom", "max_mu": round(max_mu, 4)}

        else:
            # Default fallback to centroid
            sum_y_mu = sum(y * mu for y, mu in zip(y_vals, mu_vals))
            return sum_y_mu / sum_mu, {"method": "centroid", "area": round(sum_mu, 4)}
