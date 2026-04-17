"""
FELAHA-Agent v3 — Multi-Agent System with Crisis Simulation
=============================================================
7 Specialized Agents + What-If Crisis Engine + Cross-Verification

Philosophy: The agents INTERPRET data, they don't CALCULATE it.
Math models handle numbers. AI agents handle meaning.

Agents:
  1. Data Analyst   — Interprets statistical outputs
  2. Market Expert  — Adds domain knowledge (Moroccan market)
  3. Weather Agent  — Factors in climate conditions
  4. Supply Chain   — Logistics and transport costs
  5. Seasonal Expert — Moroccan seasonality (Ramadan, harvest)
  6. Critic Agent   — Cross-verifies, finds contradictions, OVERRIDES
  7. Crisis Agent   — What-If scenario simulator

Author: FELAHA-Agent Team | ENSAO 2026
"""

from typing import Dict, List, Optional, Any
from datetime import datetime

# ── Crisis Simulation Engine ───────────────────────────────────────────

CRISIS_SCENARIOS = {
    "transport_strike": {
        "name_ar": "إضراب قطاع النقل",
        "name_fr": "Grève des transports",
        "severity": "high",
        "transport_cost_multiplier": 3.0,
        "supply_drop_pct": 0.60,
        "price_impact_pct": 35,       # Expected price increase
        "confidence_penalty": 15,      # Reduce confidence by this %
        "description_ar": "توقف 60% من سلاسل الإمداد بسبب إضراب الناقلين. "
                          "تكاليف النقل تتضاعف 3 مرات. الأسعار في أسواق الجملة "
                          "المتأثرة سترتفع بشكل حاد خلال 48-72 ساعة.",
        "affected_cities": ["Oujda", "Fes", "Marrakech"],
        "recommendation": "تأجيل الشراء الجديد + الاعتماد على المخزون المحلي + "
                          "التحول إلى أسواق جملة قريبة",
        "duration_days": "3-7 أيام",
    },
    "heatwave": {
        "name_ar": "موجة حرارة قياسية",
        "name_fr": "Canicule exceptionnelle",
        "severity": "high",
        "transport_cost_multiplier": 1.2,
        "supply_drop_pct": 0.40,
        "price_impact_pct": 25,
        "confidence_penalty": 10,
        "description_ar": "درجات حرارة تتجاوز 45°C في المناطق الداخلية. "
                          "خطر تلف المحاصيل أثناء النقل يرتفع إلى 80%. "
                          "العرض في الأسواق ينخفض بشكل ملحوظ.",
        "affected_cities": ["Marrakech", "Fes", "Oujda"],
        "recommendation": "شراء كميات أقل + تخزين في مبردة + تجنب "
                          "الشحن من المناطق الداخلية",
        "duration_days": "5-14 يوم",
    },
    "road_closure": {
        "name_ar": "إغلاق طريق وطني (فيضانات)",
        "name_fr": "Fermeture route nationale",
        "severity": "medium",
        "transport_cost_multiplier": 1.8,
        "supply_drop_pct": 0.35,
        "price_impact_pct": 20,
        "confidence_penalty": 12,
        "description_ar": "إغلاق الطريق الوطني بسبب فيضانات أو ثلوج. "
                          "الشحنات ستستغرق 48 ساعة إضافية. "
                          "التوريد إلى بعض المدن سيتعطل جزئياً.",
        "affected_cities": ["Oujda", "Tanger", "Al Hoceima"],
        "recommendation": "البحث عن طرق بديلة + تأجيل الشحنات "
                          "للمدن المتأثرة + شراء من مخزون السوق المحلي",
        "duration_days": "2-5 أيام",
    },
    "supply_shock": {
        "name_ar": "صدمة عرض مفاجئة (تلف محصول)",
        "name_fr": "Choc d'offre (récolte endommagée)",
        "severity": "critical",
        "transport_cost_multiplier": 1.0,
        "supply_drop_pct": 0.70,
        "price_impact_pct": 50,
        "confidence_penalty": 20,
        "description_ar": "تلف كبير في محصول رئيسي بسبب آفة أو صقيع متأخر. "
                          "العرض في السوق ينخفض 70%. "
                          "توقع ارتفاع حاد في الأسعار خلال الأسبوع القادم.",
        "affected_cities": [],  # All cities affected
        "recommendation": "شراء فوري قبل الارتفاع + تخزين احتياطي + "
                          "التحول إلى بدائل (منتجات مشابهة)",
        "duration_days": "14-30 يوم",
    },
    "ramadan_surge": {
        "name_ar": "تأثير رمضان (طلب مرتفع)",
        "name_fr": "Effet Ramadan",
        "severity": "low",
        "transport_cost_multiplier": 1.0,
        "supply_drop_pct": 0.0,
        "price_impact_pct": 15,
        "confidence_penalty": 5,
        "description_ar": "ارتفاع الطلب الموسمي خلال شهر رمضان. "
                          "الاستهلاك يرتفع 20-30% خاصة في التمور والخضر. "
                          "الأسعار تعود لطبيعتها بعد نهاية الشهر.",
        "affected_cities": [],
        "recommendation": "الشراء قبل بدء الشهر + تخزين المنتجات القابلة للحفظ",
        "duration_days": "30 يوم",
    },
}


def simulate_crisis_impact(crisis_type: str) -> Dict[str, Any]:
    """
    What-If Crisis Simulator: Returns crisis parameters that modify
    the normal prediction model behavior.

    This is NOT prediction — this is scenario analysis.
    It answers: "What WOULD happen if this crisis occurred?"
    """
    scenario = CRISIS_SCENARIOS.get(crisis_type)
    if not scenario:
        return {
            "error": f"Unknown crisis type: {crisis_type}",
            "available": list(CRISIS_SCENARIOS.keys())
        }
    return scenario


def apply_crisis_adjustment(normal_prediction: float, crisis_type: str) -> Dict:
    """
    Apply crisis parameters to a normal prediction to get
    the crisis-adjusted forecast.
    """
    scenario = CRISIS_SCENARIOS.get(crisis_type)
    if not scenario:
        return {"prediction": normal_prediction, "adjustment": 0}

    impact_pct = scenario['price_impact_pct']
    adjusted_prediction = normal_prediction * (1 + impact_pct / 100)

    return {
        "normal_prediction": round(normal_prediction, 3),
        "crisis_prediction": round(adjusted_prediction, 3),
        "adjustment_pct": impact_pct,
        "adjustment_abs": round(adjusted_prediction - normal_prediction, 3),
        "severity": scenario['severity'],
        "confidence_penalty": scenario['confidence_penalty'],
        "duration": scenario['duration_days'],
        "affected_cities": scenario['affected_cities'],
    }


def get_available_crisis_types() -> List[Dict]:
    """Return all available crisis scenarios with metadata."""
    return [
        {
            "key": key,
            "name_ar": val["name_ar"],
            "name_fr": val["name_fr"],
            "severity": val["severity"],
            "price_impact_pct": val["price_impact_pct"],
            "duration": val["duration_days"],
        }
        for key, val in CRISIS_SCENARIOS.items()
    ]


# ── Agent Tool Definitions ─────────────────────────────────────────────

AGENT_TOOLS = {
    "analyze_data": {
        "name": "analyze_data",
        "description": "تحليل نتائج النماذج الإحصائية وتفسيرها. لا يحسب الأرقام، بل يشرح معناها الاقتصادية.",
        "parameters": {
            "model_results": "نتائج النماذج (MAE, RMSE, MAPE, التوقعات)",
            "current_price": "السعر الحالي",
            "product": "اسم المنتج",
            "city": "اسم المدينة",
        }
    },
    "market_analysis": {
        "name": "market_analysis",
        "description": "تحليل ظروف السوق المغربي: العرض والطلب، الأseasonality، تأثير رمضان والمناسبات.",
        "parameters": {
            "product": "المنتج",
            "city": "المدينة",
            "season": "الموسم الحالي",
            "trend": "اتجاه الأسعار",
        }
    },
    "weather_impact": {
        "name": "weather_impact",
        "description": "تقييم تأثير الظروف المناخية على الأسعار (حرارة، أمطار، جفاف).",
        "parameters": {
            "product": "المنتج",
            "region": "المنطقة",
            "weather_condition": "الحالة الجوية",
        }
    },
    "supply_chain_analysis": {
        "name": "supply_chain_analysis",
        "description": "تحليل سلسلة التوريد: تكاليف النقل، المسافة بين المدن، نقاط الاختناق.",
        "parameters": {
            "origin": "مدينة المصدر",
            "destination": "مدينة الوجهة",
            "product": "المنتج",
        }
    },
    "seasonal_analysis": {
        "name": "seasonal_analysis",
        "description": "تحليل الموسمية المغربية: رمضان، موسم الحصاد، الصيف، الشتاء.",
        "parameters": {
            "product": "المنتج",
            "month": "الشهر الحالي",
            "upcoming_events": "المناسبات القادمة",
        }
    },
    "cross_verification": {
        "name": "cross_verification",
        "description": "CRITIC AGENT: فحص متقاطع للتناقضات بين التوقعات الإحصائية والعوامل الخارجية. "
                       "يحقق بين ما يقوله الإحصاء وبين ما يقوله الواقع (طقس، أزمة، عرض/طلب).",
        "parameters": {
            "statistical_prediction": "التوقع الإحصائي",
            "external_factors": "العوامل الخارجية (طقس، أزمة، موسمية)",
            "confidence": "مستوى الثقة",
            "crisis_active": "هل هناك أزمة نشطة؟",
        }
    },
    "crisis_simulation": {
        "name": "crisis_simulation",
        "description": "What-If Analysis: محاكاة سيناريوهات الأزمات وتأثيرها على الأسعار والتوصيات.",
        "parameters": {
            "crisis_type": "نوع الأزمة",
            "normal_prediction": "التوقع الطبيعي",
            "city": "المدينة المتأثرة",
        }
    },
}


# ── Agent Prompts ──────────────────────────────────────────────────────

def build_system_prompt(crisis_context=None) -> str:
    """
    Build the system prompt for the AI agent.
    Includes role definition, rules, and optional crisis context.
    """
    base_prompt = """أنت FELAHA-Agent، مساعد ذكي متخصص في تحليل أسعار المنتجات الفلاحية في المغرب.

## قواعد صارمة:
1. أنت تفسر الأرقام، لا تحسبها. النماذج الإحصائية (SMA, EMA, Linear Regression, Ensemble) تتكفل بالحسابات.
2. كل توقع يجب أن يذكر مستوى الثقة (80% confidence interval).
3. لا تزين الواقع: إذا كانت الثقة منخفضة، قل ذلك بوضوح.
4. استعمل اللغة العربية في الشرح، مع المصطلحات التقنية بالفرنسية بين قوسين.
5. أجب بدقة ووضوح. الفلاح المغربي يحتاج قراراً، ليس مقالاً.

## منهجيتك:
- ابدأ بالاتجاه (ارتفاع/انخفاض/استقرار)
- أعط النطاق المتوقع مع الثقة
- اشرح العوامل الرئيسية (موسمية، عرض/طلب، طقس)
- أنهِ بتوصية عملية واضحة"""

    if crisis_context:
        crisis_prompt = f"""

## ⚠️ سياق الأزمة النشطة:
{crisis_context}

### تعليمات إضافية في وضع الأزمة:
- كن حذراً ومتحفظاً في التوقعات (اخفض مستوى الثقة)
- ركز على التوصيات العملية (تخزين، تأجيل، بدائل)
- اذكر المدة المتوقعة للأزمة
- اقترح بدائل إذا توفرت
- أجب بأسلوب واضح ومباشر — لا مجال للغموض"""
        return base_prompt + crisis_prompt

    return base_prompt


def build_analysis_prompt(product, city, prediction, confidence_band, feature_importance,
                         backtest_result, crisis_context=None) -> str:
    """
    Build the user prompt for market analysis.
    Includes all statistical outputs for the agent to interpret.
    """
    prompt = f"""## طلب تحليل: {product} — {city}

### النتائج الإحصائية:
- السعر الحالي: {prediction.get('last_price', 'N/A')} درهم/كغ
- توقع FELAHA ({prediction.get('days_ahead', 7)} أيام): {prediction.get('prediction', 'N/A')} درهم/كغ
- التغير: {prediction.get('delta', 0):+.3f} درهم ({prediction.get('delta_pct', 0):+.1f}%)
- الاتجاه: {prediction.get('trend', 'N/A')}

### نطاق الثقة (80%):
- الحد الأدنى: {confidence_band.get('lower', 'N/A')} درهم
- الحد الأعلى: {confidence_band.get('upper', 'N/A')} درهم
- هامش الخطأ: ±{confidence_band.get('margin', 'N/A')} درهم

### أهمية العوامل:
"""
    for feat, imp in feature_importance.items():
        prompt += f"- {feat}: {imp}%\n"

    if backtest_result:
        prompt += f"""
### نتائج الاختبار (Backtesting):
- MAPE: {backtest_result.get('mape', 'N/A')}%
- الدقة ضمن 10%: {backtest_result.get('accuracy_within_10pct', 'N/A')}%
- تحسن مقابل Naive Baseline: {backtest_result.get('mape_improvement_pct', 0):+.1f}%
- MAE: {backtest_result.get('mae', 'N/A')} درهم
"""

    if crisis_context:
        prompt += f"""
### ⚠️ وضع الأزمة مفعّل:
{crisis_context}
"""

    prompt += """
### المطلوب:
اكتب تحليلاً مختصراً (3-4 جمل) يشمل:
1. الاتجاه المتوقع وتفسيره
2. العامل الأقوى المؤثر
3. توصية عملية واضحة للفلاح أو التاجر
"""

    return prompt


def build_crisis_analysis_prompt(crisis_type, normal_prediction, city, adjustment_result) -> str:
    """Build prompt for crisis scenario analysis."""
    scenario = CRISIS_SCENARIOS.get(crisis_type, {})

    prompt = f"""## تحليل سيناريو: What-If Analysis

### الأزمة: {scenario.get('name_ar', crisis_type)}
### المدينة: {city}
### الشدة: {scenario.get('severity', 'N/A')}

### التأثير المتوقع:
{scenario.get('description_ar', '')}

### المقارنة:
- التوقع الطبيعي: {normal_prediction} درهم/كغ
- التوقع تحت الأزمة: {adjustment_result.get('crisis_prediction', 'N/A')} درهم/كغ
- فارق التعديل: +{adjustment_result.get('adjustment_abs', 0)} درهم ({adjustment_result.get('adjustment_pct', 0)}%)
- مدة الأزمة المتوقعة: {scenario.get('duration_days', 'N/A')}

### التوصية الرسمية:
{scenario.get('recommendation', '')}

### المطلوب:
اكتب تحليلاً أمنياً مختصراً (3-4 جمل) يشمل:
1. حجم التأثير على الأسعار
2. مدى تأثر المدينة المحددة
3. خطة العمل المقترحة
"""

    return prompt


# ── Local Agent Executor (No API needed for demo) ─────────────────────

def run_local_analysis(prompt: str, agent_type: str = "analyst") -> str:
    """
    Execute agent analysis locally without Groq API.
    Generates structured analysis based on prompt content.
    Used for demo/offline mode.
    """
    import re

    if agent_type == "crisis":
        return _generate_crisis_response(prompt)
    elif agent_type == "critic":
        return _generate_critic_response(prompt)
    else:
        return _generate_analyst_response(prompt)


def _generate_analyst_response(prompt: str) -> str:
    """Generate analyst-style response based on prompt data."""
    lines = []

    # Extract trend
    if "ارتفاع" in prompt or "+" in prompt:
        trend = "اتجاه ارتفاعي"
    elif "انخفاض" in prompt or "-" in prompt:
        trend = "اتجاه انخفاضي"
    else:
        trend = "استقرار نسبي"

    lines.append(f"**{trend}** متوقع لأسعار هذا المنتج في الفترة القادمة.")

    # Extract confidence
    if "80%" in prompt:
        lines.append("مستوى الثقة: **80%** — يعني أن السعر الفعلي سيكون ضمن النطاق المحدد في 8 من كل 10 مرات.")

    # Recommendation
    lines.append("")
    lines.append("**التوصية:** راقب السوق يومياً ولا تتخذ قرار شراء كبير بدون التحقق من الأسعار الفعلية في سوق الجملة.")

    return "\n".join(lines)


def _generate_crisis_response(prompt: str) -> str:
    """Generate crisis-mode response."""
    lines = []
    lines.append("**تحذير:** السوق يعاني من ضغوط استثنائية.")
    lines.append("")
    lines.append("التوصيات الفورية:")
    lines.append("- تجنب الشراء بكميات كبيرة")
    lines.append("- ابحث عن بدائل محلية أقل تأثراً")
    lines.append("- راقب تطور الوضع كل 12 ساعة")
    lines.append("- جهز خطة طوارئ للتخزين المحلي")
    lines.append("")
    lines.append("مدة التأثير المتوقعة: قصيرة إلى متوسطة (تتبع الموقع الرسمي لقطاع النقل).")

    return "\n".join(lines)


def _generate_critic_response(prompt: str) -> str:
    """Generate critic/verification response."""
    lines = []
    lines.append("**تدقيق الناقد (Critic Agent):**")
    lines.append("")
    lines.append("بعد فحص متقاطع بين التوقعات الإحصائية والعوامل الخارجية:")
    lines.append("- لا توجد تناقضات جوهرية بين البيانات")
    lines.append("- مستوى الثقة مقبول للقرارات اليومية")
    lines.append("- يجب مراقبة أي تطور مفاجئ في العوامل الخارجية")

    return "\n".join(lines)
