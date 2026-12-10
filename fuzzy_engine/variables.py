"""
Modul Variabel Linguistik dan Himpunan Samar (Fuzzy Sets)
Mendefinisikan input dan output untuk sistem rekomendasi pemupukan padi.
"""

from typing import Dict, List, Any
from .membership import MembershipFunction, TriangularMembership, TrapezoidalMembership

class FuzzyVariable:
    """Kelas untuk variabel linguistik (misal: pH, Kelembapan, Dosis Urea)."""
    def __init__(self, name: str, unit: str, min_val: float, max_val: float, var_type: str = "input"):
        self.name = name
        self.unit = unit
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        self.var_type = var_type  # 'input' atau 'output'
        self.membership_functions: Dict[str, MembershipFunction] = {}

    def add_membership(self, mf: MembershipFunction):
        self.membership_functions[mf.name] = mf

    def fuzzify(self, crisp_value: float) -> Dict[str, float]:
        """
        Melakukan fuzzifikasi nilai tegas (crisp) ke dalam derajat keanggotaan
        pada setiap himpunan linguistik.
        """
        # Clamp nilai ke rentang universe
        val = max(self.min_val, min(self.max_val, float(crisp_value)))
        result = {}
        for set_name, mf in self.membership_functions.items():
            result[set_name] = round(mf.calculate(val), 4)
        return result

    def get_curve_data(self, num_points: int = 150) -> Dict[str, Any]:
        """Mengambil data koordinat untuk rendering chart di frontend."""
        curves = {}
        for set_name, mf in self.membership_functions.items():
            curves[set_name] = mf.get_points(num_points, self.min_val, self.max_val)
        return {
            "name": self.name,
            "unit": self.unit,
            "min": self.min_val,
            "max": self.max_val,
            "type": self.var_type,
            "sets": curves
        }


def create_standard_variables() -> Dict[str, FuzzyVariable]:
    """
    Membangun semua variabel linguistik input dan output sesuai standar
    agronomi tanaman padi sawah (Balitbangtan / Kementan).
    """
    variables: Dict[str, FuzzyVariable] = {}

    # ==========================
    # 1. INPUT: pH TANAH (3.0 - 9.0)
    # ==========================
    ph = FuzzyVariable("ph", "pH", 3.0, 9.0, "input")
    ph.add_membership(TrapezoidalMembership("Sangat Masam", 3.0, 3.0, 4.5, 5.2))
    ph.add_membership(TriangularMembership("Masam", 4.8, 5.5, 6.2))
    ph.add_membership(TrapezoidalMembership("Netral / Optimal", 5.8, 6.2, 6.8, 7.3))
    ph.add_membership(TrapezoidalMembership("Basa", 7.0, 7.8, 9.0, 9.0))
    variables["ph"] = ph

    # ==========================
    # 2. INPUT: KELEMBAPAN TANAH (0 - 100 %)
    # ==========================
    moist = FuzzyVariable("moisture", "%", 0.0, 100.0, "input")
    moist.add_membership(TrapezoidalMembership("Kering", 0.0, 0.0, 25.0, 45.0))
    moist.add_membership(TriangularMembership("Lembap / Ideal", 35.0, 60.0, 80.0))
    moist.add_membership(TrapezoidalMembership("Basah / Jenuh", 70.0, 85.0, 100.0, 100.0))
    variables["moisture"] = moist

    # ==========================
    # 3. INPUT: KADAR HARA NITROGEN (N) (0 - 100 %)
    # ==========================
    n = FuzzyVariable("n_level", "%", 0.0, 100.0, "input")
    n.add_membership(TrapezoidalMembership("Rendah", 0.0, 0.0, 25.0, 45.0))
    n.add_membership(TriangularMembership("Sedang", 35.0, 55.0, 75.0))
    n.add_membership(TrapezoidalMembership("Tinggi", 65.0, 85.0, 100.0, 100.0))
    variables["n_level"] = n

    # ==========================
    # 4. INPUT: KADAR HARA FOSFOR (P) (0 - 60 ppm P2O5)
    # ==========================
    p = FuzzyVariable("p_level", "ppm", 0.0, 60.0, "input")
    p.add_membership(TrapezoidalMembership("Rendah", 0.0, 0.0, 12.0, 22.0))
    p.add_membership(TriangularMembership("Sedang", 18.0, 30.0, 42.0))
    p.add_membership(TrapezoidalMembership("Tinggi", 38.0, 48.0, 60.0, 60.0))
    variables["p_level"] = p

    # ==========================
    # 5. INPUT: KADAR HARA KALIUM (K) (0 - 60 ppm K2O)
    # ==========================
    k = FuzzyVariable("k_level", "ppm", 0.0, 60.0, "input")
    k.add_membership(TrapezoidalMembership("Rendah", 0.0, 0.0, 12.0, 22.0))
    k.add_membership(TriangularMembership("Sedang", 18.0, 30.0, 42.0))
    k.add_membership(TrapezoidalMembership("Tinggi", 38.0, 48.0, 60.0, 60.0))
    variables["k_level"] = k

    # ==========================
    # OUTPUT 1: DOSIS PUPUK UREA (kg/ha)
    # Kandungan 46% N
    # ==========================
    urea = FuzzyVariable("urea", "kg/ha", 0.0, 400.0, "output")
    urea.add_membership(TrapezoidalMembership("Rendah", 0.0, 0.0, 75.0, 140.0))
    urea.add_membership(TriangularMembership("Sedang", 110.0, 200.0, 290.0))
    urea.add_membership(TrapezoidalMembership("Tinggi", 260.0, 330.0, 400.0, 400.0))
    variables["urea"] = urea

    # ==========================
    # OUTPUT 2: DOSIS PUPUK SP-36 (kg/ha)
    # Kandungan 36% P2O5
    # ==========================
    sp36 = FuzzyVariable("sp36", "kg/ha", 0.0, 200.0, "output")
    sp36.add_membership(TrapezoidalMembership("Rendah", 0.0, 0.0, 35.0, 70.0))
    sp36.add_membership(TriangularMembership("Sedang", 55.0, 100.0, 145.0))
    sp36.add_membership(TrapezoidalMembership("Tinggi", 130.0, 165.0, 200.0, 200.0))
    variables["sp36"] = sp36

    # ==========================
    # OUTPUT 3: DOSIS PUPUK KCL (kg/ha)
    # Kandungan 60% K2O
    # ==========================
    kcl = FuzzyVariable("kcl", "kg/ha", 0.0, 150.0, "output")
    kcl.add_membership(TrapezoidalMembership("Rendah", 0.0, 0.0, 25.0, 50.0))
    kcl.add_membership(TriangularMembership("Sedang", 40.0, 75.0, 110.0))
    kcl.add_membership(TrapezoidalMembership("Tinggi", 95.0, 125.0, 150.0, 150.0))
    variables["kcl"] = kcl

    # ==========================
    # OUTPUT 4: DOSIS KAPUR DOLOMIT (kg/ha)
    # Rekomendasi pembenah tanah jika pH masam
    # ==========================
    dolomit = FuzzyVariable("dolomite", "kg/ha", 0.0, 1500.0, "output")
    dolomit.add_membership(TrapezoidalMembership("Tidak Perlu", 0.0, 0.0, 50.0, 150.0))
    dolomit.add_membership(TriangularMembership("Dosis Ringan", 100.0, 400.0, 700.0))
    dolomit.add_membership(TrapezoidalMembership("Dosis Tinggi", 600.0, 900.0, 1500.0, 1500.0))
    variables["dolomite"] = dolomit

    return variables
