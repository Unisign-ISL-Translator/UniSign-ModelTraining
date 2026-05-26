"""
Map and extract סרטונים (test videos) into the Skeleton-JSON/normalized/ folder.

This script:
1. Maps Hebrew filenames to their romanized gloss names
2. Extracts skeleton from each video using MediaPipe
3. Saves normalized JSON into the correct gloss subfolder

Usage:
    python map_and_extract_test_videos.py
"""
import shutil
import sys
import tempfile
from pathlib import Path

from extract_skeleton_dataset import extract_video_to_json

# ── Hebrew filename → romanized gloss mapping ────────────────────────────────
# Only includes videos that map to classes in our 115-class dataset.
# Videos with (1)/(2) variants map to the same gloss.
FILENAME_TO_GLOSS = {
    "אבא.mp4": "aba",
    "אח .mp4": "ach",
    "אחות (מקצוע) (1).mp4": "achot-miktzoa",
    "אחות.mp4": "achot",
    "אחת.mp4": "echad",
    "איך  כיצד.mp4": "eich",
    "אימא.mp4": "ima",
    "איפה .mp4": "eifo",
    "איש.mp4": "ish",
    "אישה  גברת.mp4": "isha",
    "אני.mp4": "ani",
    "ארבע.mp4": "arba",
    "אתה.mp4": "ata",
    "בבקשה.mp4": "bevakasha",
    "ביצה.mp4": "beitzim",
    "בית.mp4": "bayit",
    "בן (זכר) (1).mp4": "ben",
    "בן זוג (חבר).mp4": "chaver-a",
    "בנק.mp4": "bank",
    "בעל .mp4": "baal",
    "בת (נקבה) (1) .mp4": "bat",
    "בת זוג (חברה).mp4": "chaver-a",
    "גדול (אביזר) .mp4": "gadol",
    "דואר.mp4": "doar",
    "זול.mp4": "zol",
    "חדש.mp4": "chadash",
    "חולה.mp4": "choleh",
    "חלב.mp4": "chalav",
    "חם.mp4": "cham",
    "חמש.mp4": "chamesh",
    "חשוב.mp4": "chashuv",
    "חתימה .mp4": "chatima",
    "טוב (חיובי).mp4": "tov",
    "טלפון.mp4": "telefon",
    "טעות (שגיאה) .mp4": "taut",
    "ילד.mp4": "yeled",
    "ילדה.mp4": "yalda",
    "יפה (מראה חיצוני) .mp4": "yafe",
    "יקר (כסף) .mp4": "yakar",
    "ירקות.mp4": "yerakot",
    "יש.mp4": "yesh",
    "ישן .mp4": "yashan",
    "כאב.mp4": "keev",
    "כמה.mp4": "kama",
    "כרטיס.mp4": "kartis",
    "לא .mp4": "lo",
    "לא חשוב .mp4": "lo-chashuv",
    "לא טוב.mp4": "lo-tov",
    "לאהוב (מישהו) .mp4": "leehov",
    "לאהוב (משהו) .mp4": "leehov",
    "לאט.mp4": "leat",
    "לאכול.mp4": "leechol",
    "לבוא (1).mp4": "lavo",
    "לבוא (2).mp4": "lavo",
    "לדבר.mp4": "ledaber",
    "לדעת (ידע) .mp4": "ladaat",
    "להבין.mp4": "lehavin",
    "להפקיד (הכניס כסף לחשבון).mp4": "lehafkid",
    "להרגיש.mp4": "lehargish",
    "לחם (מוצר מזון)  (2) .mp4": "lechem",
    "לחם (מוצר מזון) (1).mp4": "lechem",
    "לחץ .mp4": "lachutz",
    "לישון (לנום).mp4": "lishon",
    "לכתוב.mp4": "lichtov",
    "ללכת (ברגל) .mp4": "lalechet",
    "ללמוד.mp4": "lilmod",
    "למה .mp4": "lama",
    "לעבוד.mp4": "laavod",
    "לקום (1).mp4": "lakum",
    "לקום (2).mp4": "lakum",
    "לקנות.mp4": "liknot",
    "לקרוא (1).mp4": "likro",
    "לקרוא (2).mp4": "likro",
    "לראות .mp4": "lirot",
    "לשבת.mp4": "lashevet",
    "לשלוח.mp4": "lishloach",
    "לשלם (1).mp4": "leshalem",
    "לשלם (2).mp4": "leshalem",
    "לשמוע .mp4": "lishmoa",
    "לשתות.mp4": "lishtot",
    "מבולבל.mp4": "mevulbal",
    "מה.mp4": "ma",
    "מהר .mp4": "maher",
    "מזכיר (משרד).mp4": "pakid",
    "מי.mp4": "mi",
    "מים.mp4": "mayim",
    "מלא (כלי).mp4": "male",
    "משפחה.mp4": "mishpacha",
    "מתי.mp4": "matai",
    "נכון (צודק) .mp4": "nachon",
    "נקי.mp4": "naki",
    "סבא .mp4": "saba",
    "סבתא .mp4": "savta",
    "סליחה.mp4": "slicha",
    "עייף.mp4": "ayef",
    "עצוב.mp4": "atzuv",
    "עשר.mp4": "eser",
    "פירות (אוכל).mp4": "peirot",
    "פרדה  להיפרד (לשלום) (להתראות).mp4": "shalom",
    "צמא (1).mp4": "tzame",
    "צמא (2).mp4": "tzame",
    "צריך .mp4": "tzarich",
    "קטן (אביזר) .mp4": "katan",
    "קר.mp4": "kar",
    "רופא  רפואה.mp4": "rofe",
    "ריק.mp4": "rek",
    "רעב.mp4": "raev",
    "שבע.mp4": "sheva",
    "שירותים (1).mp4": "sherutim",
    "שלו (רגוע).mp4": "ragua",
    "שלום (1).mp4": "shalom",
    "שלום (2).mp4": "shalom",
    "שלוש .mp4": "shalosh",
    "שם (כינוי מזהה).mp4": "shem",
    "שמונה.mp4": "shmone",
    "שמח.mp4": "sameach",
    "שקית .mp4": "sakit",
    "שש.mp4": "shesh",
    "שתיים.mp4": "shnayim",
    "תודה.mp4": "toda",
    "תור.mp4": "tor",
    "תינוק.mp4": "tinok",
    "תעודת זהות .mp4": "teudat-zehut",
    "תרופה.mp4": "trufa",
    "תשע.mp4": "tesha",
}

# Files to skip (not in dataset)
SKIP_FILES = {
    "אין .mp4",
    "הוצאה.mp4",
    "להמתין (לחכות הרבה זמן).mp4",
    "לעזור.mp4",
    "לקבל.mp4",
    "מחיר.mp4",
    "עצבני (1).mp4",
    "עצבני (2).mp4",
}


def main():
    base_dir = Path(__file__).resolve().parent.parent
    videos_dir = base_dir / "סרטונים"
    output_base = base_dir / "Skeleton-JSON"
    raw_dir = output_base / "raw"
    norm_dir = output_base / "normalized"

    if not videos_dir.exists():
        print(f"ERROR: Videos directory not found: {videos_dir}")
        sys.exit(1)

    # Collect video files
    video_files = sorted(videos_dir.glob("*.mp4"))
    print(f"Found {len(video_files)} videos in סרטונים/")
    print()

    success = 0
    skipped = 0
    errors = 0
    unmapped = []

    for video_path in video_files:
        filename = video_path.name

        # Skip files not in dataset
        if filename in SKIP_FILES:
            print(f"  SKIP (not in dataset): {filename}")
            skipped += 1
            continue

        # Get gloss mapping
        gloss = FILENAME_TO_GLOSS.get(filename)
        if gloss is None:
            print(f"  UNMAPPED: {filename}")
            unmapped.append(filename)
            continue

        # Create output directories
        gloss_raw_dir = raw_dir / gloss
        gloss_norm_dir = norm_dir / gloss
        gloss_raw_dir.mkdir(parents=True, exist_ok=True)
        gloss_norm_dir.mkdir(parents=True, exist_ok=True)

        # Generate output filename (use gloss + "test" + variant number)
        # Check existing files to avoid overwriting
        existing = list(gloss_norm_dir.glob(f"{gloss}_test_*_N.json"))
        variant_num = len(existing) + 1
        output_stem = f"{gloss}_test_p02_t{variant_num:02d}"

        raw_out = gloss_raw_dir / f"{output_stem}.json"
        norm_out = gloss_norm_dir / f"{output_stem}_N.json"

        print(f"  [{success+1}] {filename} → {gloss}/{output_stem}_N.json")

        try:
            # extract_video_to_json saves to a directory with fixed filenames
            # Use a temp dir, then rename the outputs
            with tempfile.TemporaryDirectory() as tmp_dir:
                extract_video_to_json(str(video_path), tmp_dir)
                tmp_raw = Path(tmp_dir) / "keypoints_raw_mediapipe.json"
                tmp_norm = Path(tmp_dir) / "keypoints_normalized.json"

                if tmp_norm.exists():
                    shutil.copy2(str(tmp_norm), str(norm_out))
                if tmp_raw.exists():
                    shutil.copy2(str(tmp_raw), str(raw_out))

            success += 1
        except Exception as e:
            print(f"    ERROR: {e}")
            errors += 1

    print()
    print("=" * 60)
    print(f"Done!")
    print(f"  Extracted: {success}")
    print(f"  Skipped (not in dataset): {skipped}")
    print(f"  Errors: {errors}")
    if unmapped:
        print(f"  Unmapped files ({len(unmapped)}):")
        for f in unmapped:
            print(f"    - {f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
