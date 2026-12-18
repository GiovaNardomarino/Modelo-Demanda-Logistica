"""Compara o ajuste exato com todas as alocações viáveis em instâncias pequenas."""
import json
import unittest
from functools import lru_cache
from itertools import accumulate, combinations_with_replacement, product
from pathlib import Path

import numpy as np


@lru_cache(None)
def distribuicoes(total, lote, semanas):
    """Enumera as semanas das cargas e da sobra pelas regras originais do MILP."""
    n, sobra = divmod(total, lote)
    opcoes = set()
    for cargas in combinations_with_replacement(range(semanas), n):
        # A sobra pode sair sozinha somente se não houver nenhuma carga cheia.
        destinos = (set(cargas) or range(semanas)) if sobra else [None]
        for destino in destinos:
            opcoes.add(tuple(lote * cargas.count(w) + sobra * (w == destino)
                             for w in range(semanas)))
    return opcoes


def custo(plano, volumes):
    # Unidades inteiras: cada tonelada adiantada custa 1000 e atrasada custa 1001.
    desvios = (v - p for v, p in zip(accumulate(volumes), accumulate(plano)))
    return sum(max(1000 * d, -1001 * d) for d in desvios)


class TestOtimalidadeCarga(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "LP_LogisticsDemand 2.ipynb"
        celulas = json.loads(path.read_text(encoding="utf-8"))["cells"]
        contexto = {"np": np}
        codigo = next("".join(c["source"]) for c in celulas
                      if c["cell_type"] == "code" and "def ajustar_carga(" in "".join(c["source"]))
        exec(codigo, contexto)
        cls.ajustar = staticmethod(contexto["ajustar_carga"])

    def test_otimo_global_por_enumeracao(self):
        for semanas in range(1, 5):
            for plano in product(range(1, 8), repeat=semanas):
                for lote in range(4, 9):
                    opcoes = distribuicoes(sum(plano), lote, semanas)
                    resultado = tuple(self.ajustar(plano, lote))
                    self.assertIn(resultado, opcoes, (plano, lote))
                    self.assertEqual(custo(plano, resultado), min(custo(plano, v) for v in opcoes),
                                     (plano, lote, resultado))

    def test_desvio_acumulado_sobra_e_preferencia_por_antecipar(self):
        casos = [
            ([12, 18, 20, 12], [0, 25, 37, 0]),
            ([13, 18, 1, 20], [0, 27, 0, 25]),
            ([12.5, 12.5], [25, 0]),
            ([10, 15], [0, 25]),
            ([3, 7], [0, 10]),
            ([25, 50, 25], [25, 50, 25]),
            ([0, 0], [0, 0]),
            ([40], [40]),
        ]
        for plano, esperado in casos:
            np.testing.assert_array_equal(self.ajustar(plano, 25), esperado)

    def test_lote_fracionario_e_muitas_cargas(self):
        # A posição da sobra pode ser muito distante da primeira carga.
        lote = 12.5
        volume = 100_000 * lote
        np.testing.assert_array_equal(self.ajustar([volume, volume + 1], lote), [volume, volume + 1])

    def test_dados_invalidos(self):
        for plano, lote in [([8, 10], 0), ([2, -1], 25), ([np.nan], 10), ([2], np.inf)]:
            with self.assertRaises(ValueError):
                self.ajustar(plano, lote)
