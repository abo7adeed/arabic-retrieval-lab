from arabic_retrieval_lab.normalize import Normalizer, light_stem

FULL = Normalizer()
RAW = Normalizer(diacritics=False, tatweel=False, alef=False, ya=False, digits=False)


def test_diacritics_removed():
    assert FULL.text("كِتَابٌ") == "كتاب"


def test_raw_keeps_diacritics():
    assert RAW.text("كِتَابٌ") != "كتاب"


def test_tatweel_removed():
    assert FULL.text("كـــتاب") == "كتاب"


def test_alef_forms_unified():
    assert FULL.text("أحمد إبراهيم آدم") == "احمد ابراهيم ادم"


def test_alef_untouched_when_rule_off():
    assert RAW.text("أحمد") == "أحمد"


def test_alef_maqsura_unified():
    assert FULL.text("مصطفى") == "مصطفي"


def test_ta_marbuta_mapping_is_optional():
    assert Normalizer().text("مدرسة") == "مدرسة"
    assert Normalizer(ta_marbuta=True).text("مدرسة") == "مدرسه"


def test_arabic_indic_digits_mapped():
    assert FULL.text("١٩٩٨") == "1998"


def test_punctuation_replaced_by_space():
    assert FULL.text("مرحبا، عالم!") == "مرحبا عالم"


def test_stopwords_removed_only_when_asked():
    assert "من" in FULL.tokens("من الكتاب")
    assert "من" not in Normalizer(stopwords=True).tokens("من الكتاب")


def test_light_stem_strips_definite_article():
    assert light_stem("الكتاب") == "كتاب"


def test_light_stem_strips_plural_suffix():
    assert light_stem("معلمون") == "معلم"


def test_light_stem_keeps_short_words():
    assert light_stem("بيت") == "بيت"


def test_light_stem_strips_one_prefix_only():
    assert light_stem("وبالكتاب") == "بالكتاب"
