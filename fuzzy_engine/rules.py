"""
Modul Basis Pengetahuan dan Aturan Inferensi (Fuzzy Rule Base)
Berisi kumpulan kaidah inferensi berbasis kepakaran agronomi pemupukan padi.
Mengakomodasi interaksi non-linear antara pH, kelembapan, dan kadar hara N-P-K.
"""

from typing import List, Dict, Any

class FuzzyRule:
    """Kelas untuk mendefinisikan satu kaidah inferensi IF-THEN."""
    def __init__(self, rule_id: str, antecedents: Dict[str, str], consequents: Dict[str, str], 
                 explanation: str, weight: float = 1.0):
        self.rule_id = rule_id
        self.antecedents = antecedents      # e.g., {"ph": "Masam", "n_level": "Rendah"}
        self.consequents = consequents      # e.g., {"urea": "Tinggi", "dolomite": "Dosis Ringan"}
        self.explanation = explanation      # Penjelasan agronomi untuk Explainable AI (XAI)
        self.weight = weight                # Bobot aturan (default 1.0)

    def evaluate_firing_strength(self, fuzzified_inputs: Dict[str, Dict[str, float]]) -> float:
        """
        Menghitung derajat kebenaran / firing strength (alpha-predicate) aturan
        menggunakan operator T-norm MIN (Mamdani AND).
        """
        alphas = []
        for var_name, term in self.antecedents.items():
            if var_name in fuzzified_inputs and term in fuzzified_inputs[var_name]:
                alphas.append(fuzzified_inputs[var_name][term])
            else:
                alphas.append(0.0)
        
        # Operator konjungsi MIN (AND)
        min_alpha = min(alphas) if alphas else 0.0
        return min_alpha * self.weight

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.rule_id,
            "antecedents": self.antecedents,
            "consequents": self.consequents,
            "explanation": self.explanation,
            "weight": self.weight
        }


def build_expert_rules() -> List[FuzzyRule]:
    """
    Membangun basis pengetahuan aturan fuzzy yang komprehensif.
    Disesuaikan dengan pedoman pemupukan padi spesifik lokasi (Kementan & BPTP).
    """
    rules: List[FuzzyRule] = []

    # ----------------------------------------------------
    # KELOMPOK ATURAN 1: REKOMENDASI UREA (NITROGEN & KONDISI TANAH)
    # ----------------------------------------------------
    rules.append(FuzzyRule(
        "R_UREA_01",
        {"n_level": "Rendah", "moisture": "Lembap / Ideal"},
        {"urea": "Tinggi"},
        "Kadar N tanah rendah dan kelembapan ideal memungkinkan penyerapan optimal, pupuk Urea diberikan dosis tinggi."
    ))

    rules.append(FuzzyRule(
        "R_UREA_02",
        {"n_level": "Rendah", "moisture": "Kering"},
        {"urea": "Sedang"},
        "Kadar N rendah namun tanah kering meningkatkan risiko volatilisasi amonia, dosis urea dikurangi ke tingkat sedang."
    ))

    rules.append(FuzzyRule(
        "R_UREA_03",
        {"n_level": "Rendah", "moisture": "Basah / Jenuh"},
        {"urea": "Tinggi"},
        "Kadar N rendah pada tanah tergenang membutuhkan Urea dosis tinggi dengan rekomendasi aplikasi bertahap (split)."
    ))

    rules.append(FuzzyRule(
        "R_UREA_04",
        {"n_level": "Sedang", "moisture": "Lembap / Ideal"},
        {"urea": "Sedang"},
        "Kadar N tanah berada pada level sedang dan tanah kondusif, dosis Urea cukup pada tingkat pemeliharaan (sedang)."
    ))

    rules.append(FuzzyRule(
        "R_UREA_05",
        {"n_level": "Sedang", "moisture": "Kering"},
        {"urea": "Rendah"},
        "Kadar N sedang pada kondisi kering berisiko memicu stres osmotik garam jika urea berlebih, dosis direndahkan."
    ))

    rules.append(FuzzyRule(
        "R_UREA_06",
        {"n_level": "Sedang", "moisture": "Basah / Jenuh"},
        {"urea": "Sedang"},
        "Kondisi tergenang dengan N sedang diberikan Urea dosis sedang untuk menggantikan potensi kehilangan pencucian."
    ))

    rules.append(FuzzyRule(
        "R_UREA_07",
        {"n_level": "Tinggi"},
        {"urea": "Rendah"},
        "Tanah sudah sangat kaya Nitrogen, pemberian urea dibatasi rendah guna mencegah rebah tanaman dan serangan hama wereng."
    ))

    rules.append(FuzzyRule(
        "R_UREA_08",
        {"ph": "Sangat Masam", "n_level": "Rendah"},
        {"urea": "Sedang"},
        "Pada pH sangat masam, aktivitas mikroba nitrifikasi terhambat sehingga efisiensi serapan N menurun; dosis dimoderasi."
    ))

    # ----------------------------------------------------
    # KELOMPOK ATURAN 2: REKOMENDASI SP-36 (FOSFOR & INTERAKSI pH TANAH)
    # ----------------------------------------------------
    rules.append(FuzzyRule(
        "R_P_01",
        {"p_level": "Rendah", "ph": "Netral / Optimal"},
        {"sp36": "Tinggi"},
        "P tanah rendah pada pH netral memiliki efisiensi serapan tinggi, berikan SP-36 dosis penuh (tinggi)."
    ))

    rules.append(FuzzyRule(
        "R_P_02",
        {"p_level": "Rendah", "ph": "Masam"},
        {"sp36": "Tinggi"},
        "P rendah pada tanah masam membutuhkan SP-36 dosis tinggi karena sebagian fosfat akan terfiksasi oleh kation Al/Fe."
    ))

    rules.append(FuzzyRule(
        "R_P_03",
        {"p_level": "Rendah", "ph": "Sangat Masam"},
        {"sp36": "Tinggi"},
        "Fiksasi fosfat sangat kuat pada pH sangat masam, butuh pasokan SP-36 tinggi disertai kapur pembenah."
    ))

    rules.append(FuzzyRule(
        "R_P_04",
        {"p_level": "Sedang", "ph": "Netral / Optimal"},
        {"sp36": "Sedang"},
        "Status P sedang pada pH optimal membutuhkan dosis SP-36 sedang untuk mempertahankan kesuburan tanaman."
    ))

    rules.append(FuzzyRule(
        "R_P_05",
        {"p_level": "Sedang", "ph": "Masam"},
        {"sp36": "Sedang"},
        "Status P sedang pada tanah masam diberikan dosis sedang sebagai buffer ketersediaan hara."
    ))

    rules.append(FuzzyRule(
        "R_P_06",
        {"p_level": "Tinggi", "ph": "Netral / Optimal"},
        {"sp36": "Rendah"},
        "Kandungan P tanah sudah mencukupi, hanya diperlukan dosis SP-36 rendah untuk pemeliharaan hara tanah."
    ))

    rules.append(FuzzyRule(
        "R_P_07",
        {"p_level": "Tinggi", "ph": "Basa"},
        {"sp36": "Rendah"},
        "Pada pH basa dengan P tinggi, tidak diperlukan penambahan P signifikan karena risiko pengendapan tri-kalsium fosfat."
    ))

    rules.append(FuzzyRule(
        "R_P_08",
        {"p_level": "Rendah", "ph": "Basa"},
        {"sp36": "Sedang"},
        "Pada pH basa hara P terikat kalsium, penambahan SP-36 diberikan tingkat sedang bersama pupuk organik."
    ))

    # ----------------------------------------------------
    # KELOMPOK ATURAN 3: REKOMENDASI KCL (KALIUM & KONDISI FISIK TANAH)
    # ----------------------------------------------------
    rules.append(FuzzyRule(
        "R_K_01",
        {"k_level": "Rendah", "moisture": "Lembap / Ideal"},
        {"kcl": "Tinggi"},
        "Kadar Kalium rendah pada kondisi lengas ideal membutuhkan pupuk KCl dosis tinggi untuk memperkuat batang dan pengisian gabah."
    ))

    rules.append(FuzzyRule(
        "R_K_02",
        {"k_level": "Rendah", "moisture": "Basah / Jenuh"},
        {"kcl": "Tinggi"},
        "K rendah pada kondisi tergenang berpotensi mengalami leaching kalium, butuh suplai KCl tinggi bertahap."
    ))

    rules.append(FuzzyRule(
        "R_K_03",
        {"k_level": "Rendah", "moisture": "Kering"},
        {"kcl": "Sedang"},
        "Kondisi tanah kering membatasi difusi ion K ke akar tanaman, KCl diberikan bertahap dengan dosis sedang."
    ))

    rules.append(FuzzyRule(
        "R_K_04",
        {"k_level": "Sedang", "moisture": "Lembap / Ideal"},
        {"kcl": "Sedang"},
        "Status Kalium sedang memerlukan dosis pemeliharaan KCl tingkat sedang guna menjaga ketahanan terhadap blas."
    ))

    rules.append(FuzzyRule(
        "R_K_05",
        {"k_level": "Sedang", "moisture": "Basah / Jenuh"},
        {"kcl": "Sedang"},
        "Status Kalium sedang pada tanah basah diberikan dosis KCl sedang."
    ))

    rules.append(FuzzyRule(
        "R_K_06",
        {"k_level": "Tinggi"},
        {"kcl": "Rendah"},
        "Kadar Kalium tanah tinggi sudah mencukupi kebutuhan pembentukan pati dan ketahanan gabah, KCl diberikan dosis rendah."
    ))

    # ----------------------------------------------------
    # KELOMPOK ATURAN 4: REKOMENDASI KAPUR DOLOMIT (PEMBENAH pH TANAH)
    # ----------------------------------------------------
    rules.append(FuzzyRule(
        "R_DOL_01",
        {"ph": "Sangat Masam"},
        {"dolomite": "Dosis Tinggi"},
        "pH tanah sangat masam (< 5.0) menimbulkan toksisitas Al/Fe, wajib diaplikasikan kapur dolomit dosis tinggi."
    ))

    rules.append(FuzzyRule(
        "R_DOL_02",
        {"ph": "Masam"},
        {"dolomite": "Dosis Ringan"},
        "pH tanah masam (5.0 - 6.0) membutuhkan pengapuran ringan untuk menaikkan pH ke kisaran netral produktif."
    ))

    rules.append(FuzzyRule(
        "R_DOL_03",
        {"ph": "Netral / Optimal"},
        {"dolomite": "Tidak Perlu"},
        "pH tanah netral berada dalam kondisi fisiologis terbaik, tidak diperlukan pengapuran."
    ))

    rules.append(FuzzyRule(
        "R_DOL_04",
        {"ph": "Basa"},
        {"dolomite": "Tidak Perlu"},
        "pH tanah basa tidak boleh diberi kapur dolomit karena dapat meningkatkan kebasaan tanah."
    ))

    return rules
