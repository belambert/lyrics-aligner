from pathlib import Path

import pytest
import torch

from lyrics_aligner.cli import Aligner
from lyrics_aligner.models import ALIGNERS, FRAME, SR, Ctc, MmsFa, W2vBert, ascii_words

SEC = FRAME / SR


@pytest.mark.parametrize(
    "text, want",
    [
        ("Ça me prend", ["ca", "me", "prend"]),
        ("It’s a cœur, l'ŒIL!", ["it's", "a", "coeur", "l'oeil"]),
        ("Straße 42", ["strasse"]),
        ("...", []),
    ],
)
def test_ascii_words(text: str, want: list[str]) -> None:
    assert ascii_words(text) == want


def emissions(heard: dict[int, int], frames: int = 30, labels: int = 3) -> torch.Tensor:
    """Emissions where each heard frame clearly has its token, and blank the rest."""
    emis = torch.full((frames, labels), -10.0)
    for f in range(frames):
        emis[f, heard.get(f, 0)] = 0.0
    return emis.log_softmax(-1)


def test_cli_lists_every_aligner() -> None:
    assert set(Aligner) == set(ALIGNERS)


class Fake(Ctc):
    name = "fake"
    labels = {"-": 0, "a": 1}

    def __init__(self) -> None:
        super().__init__("cpu")
        self.runs = 0

    def emissions(self, wav: torch.Tensor) -> torch.Tensor:
        self.runs += 1
        return emissions({10: 1}, labels=2)

    def words(self, line: str) -> list[list[int]]:
        return [[1]]


def test_caches_emissions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("lyrics_aligner.models.load", lambda path: torch.zeros(1))
    m, cache = Fake(), tmp_path / "e/t.pt"

    first = m(Path("t.flac"), ["a"], cache)
    assert cache.exists()
    assert m(Path("t.flac"), ["a"], cache) == first == [(10 * SEC, 11 * SEC)]
    assert m.runs == 1


class Windowed(Ctc):
    """Logits that tell windows and their context apart, logging each batch's size."""

    name = "windowed"

    def __init__(self, batch_size: int) -> None:
        super().__init__("cpu", batch_size=batch_size)
        self.batches: list[int] = []

    def logits(self, wavs: list[torch.Tensor]) -> list[torch.Tensor]:
        self.batches.append(len(wavs))
        # each frame's first sample, and the window's first
        return [
            torch.stack([w[::FRAME], w[0].expand(len(w[::FRAME]))], 1) for w in wavs
        ]


def test_batches_windows() -> None:
    wav = torch.randn(int(125.5 * SR))  # five windows, the last short
    alone = Windowed(1)
    want = alone.emissions(wav)
    assert alone.batches == [1] * 5
    assert len(want) == len(wav[::FRAME])

    # the last window always runs alone
    for size, batches in [(2, [2, 2, 1]), (3, [3, 1, 1]), (4, [4, 1]), (8, [4, 1])]:
        m = Windowed(size)
        assert torch.equal(m.emissions(wav), want)
        assert m.batches == batches

    short = Windowed(4)
    assert torch.equal(short.emissions(wav[: 10 * SR]), want[: 10 * SR // FRAME])
    assert short.batches == [1]


def tiny_mms() -> torch.nn.Module:
    """A randomly initialized MMS_FA-like network, with 320 samples a frame."""
    from torchaudio.models import wav2vec2_model

    torch.manual_seed(0)
    model: torch.nn.Module = wav2vec2_model(
        extractor_mode="layer_norm",
        extractor_conv_layer_config=[(16, 10, 5)] + [(16, 3, 2)] * 4 + [(16, 2, 2)] * 2,
        extractor_conv_bias=True,
        encoder_embed_dim=32,
        encoder_projection_dropout=0,
        encoder_pos_conv_kernel=128,
        encoder_pos_conv_groups=16,
        encoder_num_layers=2,
        encoder_num_heads=4,
        encoder_attention_dropout=0,
        encoder_ff_interm_features=64,
        encoder_ff_interm_dropout=0,
        encoder_dropout=0,
        encoder_layer_norm_first=True,
        encoder_layer_drop=0,
        aux_num_out=5,
    )
    return model


def tiny_w2v_bert() -> torch.nn.Module:
    """A randomly initialized w2v-BERT CTC network."""
    from transformers import Wav2Vec2BertConfig, Wav2Vec2BertForCTC

    torch.manual_seed(0)
    config = Wav2Vec2BertConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        output_hidden_size=32,
        vocab_size=5,
        position_embeddings_type="relative_key",
    )
    return Wav2Vec2BertForCTC(config)


@pytest.mark.parametrize("cls", [MmsFa, W2vBert])
def test_padding_leaves_windows_alone(
    cls: type[Ctc], monkeypatch: pytest.MonkeyPatch
) -> None:
    from transformers import SeamlessM4TFeatureExtractor

    # random weights, but the real preprocessing and masking of padded windows
    monkeypatch.setattr(MmsFa, "load", lambda self: tiny_mms())
    monkeypatch.setattr(W2vBert, "load", lambda self: tiny_w2v_bert())
    features = SeamlessM4TFeatureExtractor(padding_value=1, stride=2)
    monkeypatch.setattr(W2vBert, "features", features)
    # loud then quiet, so normalizing over the whole batch would show
    n = int(64.3 * SR)
    wav = torch.randn(n) * torch.linspace(1, 0.01, n)

    want = cls("cpu", batch_size=1).emissions(wav)
    got = cls("cpu", batch_size=3).emissions(wav)
    assert abs(len(want) - n / FRAME) <= 2
    assert got.shape == want.shape
    assert torch.allclose(got, want, atol=1e-4), (got - want).abs().max()
