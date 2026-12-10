"""
Modul Evaluasi dan Pengukuran Kinerja Model AI (Fuzzy Inference System)
Menghitung metrik akurasi kuantitatif terhadap benchmark kepakaran agronomi:
- Mean Absolute Error (MAE)
- Root Mean Square Error (RMSE)
- Mean Absolute Percentage Error (MAPE)
- Koefisien Korelasi Pearson (r)
- Tingkat Kesesuaian Toleransi (Tolerance Accuracy Rate: +/- 10% & +/- 15%)
- Pengukuran Latensi Inferensi & Throughput Sistem
"""

import json
import math
import time
from typing import Dict, List, Any
from .mamdani import MamdaniEngine
from .sugeno import SugenoEngine

class ModelEvaluator:
    def __init__(self, dataset_path: str = "data/benchmark_dataset.json"):
        self.dataset_path = dataset_path
        self.mamdani = MamdaniEngine()
        self.sugeno = SugenoEngine()
        self.dataset = self._load_dataset()

    def _load_dataset(self) -> List[Dict[str, Any]]:
        with open(self.dataset_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def evaluate_all(self, num_iterations: int = 1) -> Dict[str, Any]:
        """
        Menjalankan evaluasi komprehensif pada metode Mamdani dan Sugeno.
        """
        mamdani_preds = []
        sugeno_preds = []
        ground_truths = []

        mamdani_latencies = []
        sugeno_latencies = []

        detailed_comparisons = []

        for scenario in self.dataset:
            sc_id = scenario["id"]
            location = scenario["location"]
            inputs = scenario["inputs"]
            truth = scenario["expert_benchmark"]
            ground_truths.append(truth)

            # Benchmark Mamdani
            t0 = time.perf_counter()
            m_res = self.mamdani.infer(inputs, defuzz_method="centroid")
            m_lat = (time.perf_counter() - t0) * 1000.0
            mamdani_latencies.append(m_lat)
            mamdani_preds.append(m_res["outputs"])

            # Benchmark Sugeno
            t1 = time.perf_counter()
            s_res = self.sugeno.infer(inputs)
            s_lat = (time.perf_counter() - t1) * 1000.0
            sugeno_latencies.append(s_lat)
            sugeno_preds.append(s_res["outputs"])

            detailed_comparisons.append({
                "id": sc_id,
                "location": location,
                "inputs": inputs,
                "expert": truth,
                "mamdani": m_res["outputs"],
                "sugeno": s_res["outputs"]
            })

        # Hitung metrik evaluasi untuk masing-masing metode
        mamdani_metrics = self._calculate_metrics(ground_truths, mamdani_preds)
        sugeno_metrics = self._calculate_metrics(ground_truths, sugeno_preds)

        # Tambahkan performa waktu latensi
        mamdani_metrics["latency"] = {
            "mean_ms": round(sum(mamdani_latencies) / len(mamdani_latencies), 3),
            "min_ms": round(min(mamdani_latencies), 3),
            "max_ms": round(max(mamdani_latencies), 3)
        }
        sugeno_metrics["latency"] = {
            "mean_ms": round(sum(sugeno_latencies) / len(sugeno_latencies), 3),
            "min_ms": round(min(sugeno_latencies), 3),
            "max_ms": round(max(sugeno_latencies), 3)
        }

        report = {
            "total_scenarios": len(self.dataset),
            "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mamdani": mamdani_metrics,
            "sugeno": sugeno_metrics,
            "comparisons": detailed_comparisons
        }

        # Simpan laporan evaluasi ke file
        try:
            with open("data/evaluation_results.json", "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
        except Exception as e:
            print("Gagal menyimpan data/evaluation_results.json:", e)

        return report

    def _calculate_metrics(self, truths: List[Dict[str, float]], 
                           preds: List[Dict[str, float]]) -> Dict[str, Any]:
        """
        Menghitung MAE, RMSE, MAPE, Korelasi Pearson, dan Akurasi Toleransi.
        """
        output_vars = ["urea", "sp36", "kcl", "dolomite"]
        metrics_by_var = {}

        all_truth_vals = []
        all_pred_vals = []

        overall_mae_list = []
        overall_rmse_list = []
        overall_mape_list = []

        for var in output_vars:
            t_list = [t[var] for t in truths]
            p_list = [p[var] for p in preds]
            n = len(t_list)

            # Error absolut dan kuadrat
            abs_errors = [abs(p - t) for p, t in zip(p_list, t_list)]
            sq_errors = [(p - t) ** 2 for p, t in zip(p_list, t_list)]

            mae = sum(abs_errors) / n
            rmse = math.sqrt(sum(sq_errors) / n)

            # MAPE (hindari pembagian nol dengan epsilon atau skip nilai 0)
            mape_terms = []
            for p, t in zip(p_list, t_list):
                if t > 1e-4:
                    mape_terms.append(abs(p - t) / t * 100.0)
                else:
                    # Jika expert = 0 dan pred < 15, error dianggap sangat kecil
                    mape_terms.append(min(100.0, abs(p - t) / 10.0 * 10.0))
            mape = sum(mape_terms) / len(mape_terms) if mape_terms else 0.0

            # Pearson Correlation
            mean_t = sum(t_list) / n
            mean_p = sum(p_list) / n
            cov = sum((t - mean_t) * (p - mean_p) for t, p in zip(t_list, p_list))
            std_t = math.sqrt(sum((t - mean_t) ** 2 for t in t_list))
            std_p = math.sqrt(sum((p - mean_p) ** 2 for p in p_list))
            r = (cov / (std_t * std_p)) if (std_t * std_p) > 1e-6 else 1.0

            # Tolerance Accuracy Rate (Persentase rekomendasi dalam batas toleransi wajar agronomi)
            # Batas toleransi praktisi lapangan biasanya 15% atau 15 kg/ha
            within_tol_10 = sum(1 for p, t in zip(p_list, t_list) if abs(p - t) <= max(10.0, 0.10 * t)) / n * 100.0
            within_tol_15 = sum(1 for p, t in zip(p_list, t_list) if abs(p - t) <= max(15.0, 0.15 * t)) / n * 100.0

            metrics_by_var[var] = {
                "mae": round(mae, 2),
                "rmse": round(rmse, 2),
                "mape": round(mape, 2),
                "pearson_r": round(r, 4),
                "acc_within_10_pct": round(within_tol_10, 1),
                "acc_within_15_pct": round(within_tol_15, 1)
            }

            overall_mae_list.append(mae)
            overall_rmse_list.append(rmse)
            overall_mape_list.append(mape)
            all_truth_vals.extend(t_list)
            all_pred_vals.extend(p_list)

        # Overall summary
        return {
            "by_variable": metrics_by_var,
            "overall_mae": round(sum(overall_mae_list) / len(overall_mae_list), 2),
            "overall_rmse": round(sum(overall_rmse_list) / len(overall_rmse_list), 2),
            "overall_mape": round(sum(overall_mape_list) / len(overall_mape_list), 2),
            "global_correlation": round(self._calc_corr(all_truth_vals, all_pred_vals), 4)
        }

    def _calc_corr(self, x: List[float], y: List[float]) -> float:
        n = len(x)
        if n == 0:
            return 0.0
        mean_x = sum(x) / n
        mean_y = sum(y) / n
        cov = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
        std_x = math.sqrt(sum((xi - mean_x) ** 2 for xi in x))
        std_y = math.sqrt(sum((yi - mean_y) ** 2 for yi in y))
        if std_x * std_y > 1e-6:
            return cov / (std_x * std_y)
        return 1.0
