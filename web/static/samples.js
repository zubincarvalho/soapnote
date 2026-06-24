// Sample SOAP drafts for the model-free demo mode.
//
// Builds a plausible note from the intake form: Subjective and Objective echo the
// user's input, while Assessment and Plan come from a small template library keyed
// to the chief complaint. This is illustrative content, not model output.
"use strict";

(function () {
  // Assessment/Plan templates by clinical category. `extra` is appended only in
  // detailed mode; concise mode keeps the first sentence.
  const TEMPLATES = {
    respiratory: {
      keywords: ["cough", "sputum", "congestion", "fever", "breath", "wheeze", "chest cold", "sob", "pneumonia"],
      exam: "No acute distress. Lungs with scattered coarse breath sounds; no stridor. Oropharynx clear.",
      assessment: "Acute lower respiratory tract infection, likely viral. No findings suggesting pneumonia or respiratory compromise at this visit.",
      plan: "Supportive care with fluids, rest, and antipyretics. Reviewed return precautions for worsening dyspnea, high fever, or chest pain.",
      extra: "Consider chest radiograph and antibiotics if symptoms persist beyond seven to ten days or focal findings develop.",
    },
    musculoskeletal: {
      keywords: ["back pain", "lifting", "strain", "neck", "joint", "knee", "shoulder", "muscle", "sprain", "lumbar"],
      exam: "Localized paraspinal tenderness with preserved range of motion. Neurovascularly intact distally. Straight leg raise negative.",
      assessment: "Acute mechanical strain without red-flag features or neurologic deficit.",
      plan: "Relative rest, activity as tolerated, and scheduled NSAIDs if no contraindication. Reviewed red-flag symptoms warranting urgent reassessment.",
      extra: "Physical therapy referral if not improved within two to four weeks; imaging reserved for red flags or persistent deficit.",
    },
    uri: {
      keywords: ["sore throat", "throat", "cold", "sinus", "runny nose", "earache", "ear pain", "congested"],
      exam: "Mildly erythematous oropharynx without exudate. No tonsillar swelling. Tympanic membranes clear.",
      assessment: "Acute viral upper respiratory infection. Low likelihood of bacterial pharyngitis on current findings.",
      plan: "Symptomatic care with hydration, analgesia, and saline rinses. Reviewed expected course and return precautions.",
      extra: "Rapid strep testing if Centor criteria increase; antibiotics deferred pending results.",
    },
    headache: {
      keywords: ["headache", "migraine", "head pain", "tension"],
      exam: "Alert and oriented. No focal neurologic deficit. Neck supple without meningismus.",
      assessment: "Primary headache, consistent with tension or migraine pattern. No features suggesting a secondary cause.",
      plan: "Trial of first-line analgesia, hydration, and trigger avoidance. Headache diary advised.",
      extra: "Reviewed warning signs (thunderclap onset, fever, focal deficit) that warrant urgent evaluation.",
    },
    chronic: {
      keywords: ["hypertension", "blood pressure", "refill", "follow-up", "follow up", "med check", "diabetes", "cholesterol", "medication"],
      exam: "Well appearing, no acute distress. Cardiopulmonary exam unremarkable.",
      assessment: "Stable chronic condition for routine follow-up. No acute decompensation at this visit.",
      plan: "Continue current regimen and reinforce lifestyle measures. Routine labs ordered; follow up to review results.",
      extra: "Medication adherence reviewed; titrate therapy at next visit if targets are not met.",
    },
    abdominal: {
      keywords: ["abdominal", "stomach", "nausea", "vomiting", "diarrhea", "belly", "abdomen", "constipation"],
      exam: "Abdomen soft, non-distended, with mild generalized tenderness. No guarding or rebound.",
      assessment: "Acute self-limited gastrointestinal symptoms without peritoneal signs or dehydration.",
      plan: "Oral hydration, bland diet, and antiemetics as needed. Reviewed precautions for worsening pain, bleeding, or persistent vomiting.",
      extra: "Stool studies or imaging if symptoms persist beyond several days or alarm features develop.",
    },
    general: {
      keywords: [],
      exam: "Well appearing and in no acute distress. Focused exam unremarkable.",
      assessment: "Findings consistent with the presenting complaint. No red-flag features identified at this encounter.",
      plan: "Symptomatic management and patient education provided. Return precautions reviewed and follow-up arranged as needed.",
      extra: "Further workup to be guided by symptom course and response to initial management.",
    },
  };

  function pickCategory(text) {
    const hay = (text || "").toLowerCase();
    for (const key of Object.keys(TEMPLATES)) {
      if (key === "general") continue;
      if (TEMPLATES[key].keywords.some((kw) => hay.includes(kw))) return TEMPLATES[key];
    }
    return TEMPLATES.general;
  }

  function clean(text) {
    return (text || "").replace(/\s+/g, " ").trim();
  }

  function subjective(values) {
    const bits = [];
    const demo = [values.age && `${values.age}-year-old`, values.sex].filter(Boolean).join(" ");
    const lead = demo ? `${demo} ` : "";
    if (values.chief_complaint) {
      bits.push(`${lead}presenting with ${clean(values.chief_complaint).toLowerCase()}.`.replace(/^\w/, (c) => c.toUpperCase()));
    }
    if (values.notes) bits.push(clean(values.notes));
    return clean(bits.join(" "));
  }

  function objective(values, category) {
    const parts = [];
    if (values.vitals) parts.push(`Vitals and labs: ${clean(values.vitals)}.`);
    parts.push(category.exam);
    return clean(parts.join(" "));
  }

  function withTone(base, extra, tone) {
    if (tone === "concise") {
      const first = base.split(/(?<=\.)\s/)[0];
      return first || base;
    }
    if (tone === "detailed" && extra) return `${base} ${extra}`;
    return base;
  }

  // Returns { S, O, A, P } drawn from the intake values. No model involved.
  window.draftSampleNote = function (values) {
    const tone = (values.tone || "standard").toLowerCase();
    const category = pickCategory(`${values.chief_complaint || ""} ${values.notes || ""}`);
    return {
      S: subjective(values) || "No subjective history provided.",
      O: objective(values, category),
      A: withTone(category.assessment, category.extra, tone),
      P: withTone(category.plan, category.extra, tone),
    };
  };
})();
