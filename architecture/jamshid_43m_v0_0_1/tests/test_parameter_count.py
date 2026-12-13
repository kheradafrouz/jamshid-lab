from jamshid_43m_v0_0_1.attention import CausalSelfAttention
from jamshid_43m_v0_0_1.block import TransformerBlock
from jamshid_43m_v0_0_1.mlp import SwiGLU
from jamshid_43m_v0_0_1.normalization import RMSNorm

def count(module):
    return sum(p.numel() for p in module.parameters())

def test_component_parameter_counts():
    assert count(RMSNorm(448)) == 448
    assert count(SwiGLU(448, 1152)) == 1_548_288
    assert count(CausalSelfAttention(448, 7)) == 802_816
    assert count(TransformerBlock(448, 7, 1152)) == 2_352_000

def test_twelve_blocks_and_tied_embedding_total():
    blocks = 12 * count(TransformerBlock(448, 7, 1152))
    tied_embedding = 32_768 * 448
    final_norm = 448
    assert blocks == 28_224_000
    assert tied_embedding + blocks + final_norm == 42_904_512
