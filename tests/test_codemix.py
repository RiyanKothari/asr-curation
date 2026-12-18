from curate.codemix import canonical, code_mix, key, loanwords


def test_key_merges_spelling_variants():
    assert key("अकाउंट") == key("अकाउन्ट")            # anusvara or a nasal letter
    assert key("इफ़ेक्ट") == key("इफेक्ट")              # nukta or not
    assert key("ऑपर्चुनिटी") == key("ऑपर्च्युनिटी")   # a y-glide in the conjunct
    assert key("टाइम") == key("टाईम")                # short or long i
    assert key("फोन।") == key("फ़ोन")                 # punctuation and nukta


def test_key_keeps_different_words_apart():
    assert key("कॉल") != key("काल")                  # call / time: candra-o is not aa
    assert key("बैक") != key("बाइक")                 # back / bike: ai is not a-then-i
    assert key("தாங்க") != key("தாங்க்")              # a spoken final vowel is not a bare consonant


def test_loanwords_and_share():
    t = "मेरा अकाउन्ट बैलेंस चेक करना है"
    found = {en for _, _, en in loanwords(t, "hi")}
    assert {"account", "balance"} <= found
    assert 0 < code_mix(t, "hi") < 1
    assert code_mix("मैं घर जा रहा हूँ", "hi") == 0.0


def test_homographs_are_not_loanwords():
    assert not loanwords("அவர் வந்தார்", "ta")       # "he came": அவர் is Prisma's spelling of "hour" too
    assert not loanwords("यह ठीक है", "hi")          # यह is how Prisma heard "year"


def test_canonical_rewrites_only_loanwords():
    assert canonical("मेरा अकाउन्ट", "hi") == "मेरा अकाउंट"
    assert canonical("मैं घर जा रहा हूँ", "hi") == "मैं घर जा रहा हूँ"
    assert canonical("hello world", "xx") == "hello world"
