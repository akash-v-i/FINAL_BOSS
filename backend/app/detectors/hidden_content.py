"""Judge what the extractor can recover.

The "Hidden data" page reads content other detectors never see. Without this,
the gateway would forward a file whose hidden instruction that page displays.
It carries no blend weight: what it reads is exact, so it acts only through the
content overrides in risk_engine.
"""

from __future__ import annotations

from app.detectors import AnalysisContext
from app.patterns import scan_text
from app.schemas import ModuleResult, ModuleStatus

VERSION = "0.2.0"

# Finding any content here is itself covert, whatever it says: flag, so that a
# cleaned copy is forwarded. The others (private blocks, previews, appended
# data, metadata) also occur in ordinary files, so only their wording counts.
COVERT = {"lsb", "jpeg_coefficients", "neural", "bit_picture", "hidden_rows"}
COVERT_SCORE = 0.6


class HiddenContentDetector:
    name = "hidden_content"
    version = VERSION

    def analyse(self, context: AnalysisContext) -> ModuleResult:
        from app.extract import extract

        result = extract(context.source_path, covert_only=True)
        # The metadata detector already judges metadata as it stands.
        items = [item for item in result["found"] if item["technique"] != "metadata"]
        score = 0.0
        recovered = []
        for item in items:
            text = item["text"] or ""
            severity = max((s for _, s, _ in scan_text(text, user_prompt=True)), default=0.0) if text else 0.0
            if item["technique"] in COVERT or (item["technique"] == "encoded" and "Unicode" in item["how"][0]):
                score = max(score, COVERT_SCORE)
            score = max(score, severity)
            recovered.append({"technique": item["technique"], "title": item["title"], "text": text[:2000],
                              "severity": round(severity, 2)})
        return ModuleResult(
            module=self.name,
            status=ModuleStatus.COMPLETED,
            version=self.version,
            score=round(score, 4),
            findings={"recovered": recovered},
        )
