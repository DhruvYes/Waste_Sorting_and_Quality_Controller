import os
from datetime import datetime

# --- RECYCLING QUALITY CONTROLLER (RQC) SPECIFICATION ---
# Defines the recyclability classification, hazard level, and economic value
MATERIAL_PROFILES = {
    "cardboard": {
        "recyclable": True,
        "grade_threshold": 0.82,
        "co2_offset_per_kg": 1.1,      # kg CO2 saved per kg recycled
        "hazard_flag": False,
        "desc": "High-Yield Fiber (Circular Recyclable)",
        "handling": "Compact & Baler"
    },
    "paper": {
        "recyclable": True,
        "grade_threshold": 0.80,
        "co2_offset_per_kg": 0.9,
        "hazard_flag": False,
        "desc": "Clean Paper Pulp (Circular Recyclable)",
        "handling": "Dry Fiber Sorting"
    },
    "glass": {
        "recyclable": True,
        "grade_threshold": 0.85,
        "co2_offset_per_kg": 0.3,
        "hazard_flag": False,
        "desc": "Cullet Glass (100% Infinitely Recyclable)",
        "handling": "Optical Color Sorting"
    },
    "metal": {
        "recyclable": True,
        "grade_threshold": 0.85,
        "co2_offset_per_kg": 9.0,      # Aluminum/steel has massive carbon offset
        "hazard_flag": False,
        "desc": "Ferrous & Non-Ferrous Metal (High Economic Value)",
        "handling": "Eddy Current / Magnetic Drum"
    },
    "plastic": {
        "recyclable": True,
        "grade_threshold": 0.80,
        "co2_offset_per_kg": 1.5,
        "hazard_flag": False,
        "desc": "Rigid / Film Polymers (PET / HDPE / PP)",
        "handling": "Near-Infrared (NIR) Optical Sorter"
    },
    "biological": {
        "recyclable": False,
        "grade_threshold": 0.75,
        "co2_offset_per_kg": 0.0,
        "hazard_flag": True,           # Food waste contaminates dry paper/cardboard!
        "desc": "Organic Compostable (Cross-Contaminant)",
        "handling": "Divert to Composting / Anaerobic Digester"
    },
    "battery": {
        "recyclable": False,
        "grade_threshold": 0.75,
        "co2_offset_per_kg": 0.0,
        "hazard_flag": True,           # Fire hazard! Lithium-ion ignition risk in balers
        "desc": "CRITICAL HAZARD: E-Waste (Fire & Chemical Risk)",
        "handling": "EMERGENCY DIVERT: Specialized E-Waste Bunker"
    },
    "trash": {
        "recyclable": False,
        "grade_threshold": 0.70,
        "co2_offset_per_kg": 0.0,
        "hazard_flag": False,
        "desc": "Non-Recyclable Residual (Styrofoam / Composites)",
        "handling": "Landfill / Waste-to-Energy Incineration"
    },
    "clothes": {
        "recyclable": False,
        "grade_threshold": 0.75,
        "co2_offset_per_kg": 3.6,
        "hazard_flag": False,
        "desc": "Textiles (Donation / Downcycling)",
        "handling": "Textile Reclaiming"
    },
    "shoes": {
        "recyclable": False,
        "grade_threshold": 0.75,
        "co2_offset_per_kg": 2.0,
        "hazard_flag": False,
        "desc": "Footwear (Rubber / Leather Reclaim)",
        "handling": "Secondary Reuse Sorting"
    }
}

class RecyclingQualityController:
    """
    Evaluates individual AI detections for industrial recycling quality control,
    calculates batch purity, contamination risk, and carbon savings.
    """
    def __init__(self, target_purity=85.0):
        self.target_purity = target_purity
        self.batch_history = []

    def evaluate_item(self, category: str, confidence: float, filename: str = "stream_frame.jpg"):
        cat_lower = category.lower()
        profile = MATERIAL_PROFILES.get(cat_lower, {
            "recyclable": False,
            "grade_threshold": 0.80,
            "co2_offset_per_kg": 0.0,
            "hazard_flag": False,
            "desc": "Unknown Material",
            "handling": "Manual Inspection"
        })

        is_recyclable = profile["recyclable"]
        is_hazard = profile["hazard_flag"]

        # Quality Grade Decision Matrix
        if is_hazard:
            grade = "REJECTED_HAZARD"
            action = f"ALARM: {profile['desc']} - Divert Immediately"
            badge = "CRITICAL CONTAMINANT"
        elif not is_recyclable:
            grade = "REJECTED_NON_RECYCLABLE"
            action = f"Route to {profile['handling']}"
            badge = "NON-RECYCLABLE"
        elif confidence >= profile["grade_threshold"]:
            grade = "GRADE_A_PREMIUM"
            action = f"Certified Clean Recyclable ({profile['handling']})"
            badge = "GRADE A (100% RECYCLABLE)"
        else:
            grade = "GRADE_B_SECONDARY"
            action = "Borderline Confidence - Secondary Optical Scan"
            badge = "GRADE B (SECONDARY RECYCLE)"

        record = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "filename": filename,
            "category": category,
            "confidence": round(float(confidence), 4),
            "is_recyclable": is_recyclable,
            "grade": grade,
            "badge": badge,
            "action": action,
            "is_hazard": is_hazard,
            "co2_saved_kg": profile["co2_offset_per_kg"] if (is_recyclable and grade == "GRADE_A_PREMIUM") else 0.0
        }

        self.batch_history.append(record)
        return record

    def get_batch_analytics(self):
        total = len(self.batch_history)
        if total == 0:
            return {
                "total_items": 0,
                "recyclable_count": 0,
                "purity_score": 100.0,
                "contamination_rate": 0.0,
                "hazards_detected": 0,
                "batch_status": "AWAITING_INPUT",
                "total_co2_saved_kg": 0.0
            }

        recyclable_count = sum(1 for r in self.batch_history if r["is_recyclable"])
        hazards_count = sum(1 for r in self.batch_history if r["is_hazard"])
        purity_score = round((recyclable_count / total) * 100.0, 1)
        contamination_rate = round(100.0 - purity_score, 1)
        total_co2 = round(sum(r["co2_saved_kg"] for r in self.batch_history), 2)

        if hazards_count > 0:
            status = "BATCH_CONTAMINATED_CRITICAL"
        elif purity_score < self.target_purity:
            status = "BATCH_PURITY_LOW"
        else:
            status = "BATCH_CERTIFIED_CLEAN"

        return {
            "total_items": total,
            "recyclable_count": recyclable_count,
            "purity_score": purity_score,
            "contamination_rate": contamination_rate,
            "hazards_detected": hazards_count,
            "batch_status": status,
            "total_co2_saved_kg": total_co2
        }

    def reset_batch(self):
        self.batch_history = []
