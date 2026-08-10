from deepspeed.runtime.hs_offload.codecs import CODEC_REGISTRY


def test_release_exposes_only_paper_codecs():
    assert set(CODEC_REGISTRY) == {"fp16", "qbi", "qbi_adaptive", "qbclerp"}
