"""Integração das células de carga com dados sintéticos após o tratamento das FEs."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd


NOTEBOOK = Path(__file__).resolve().parents[1] / "LP_LogisticsDemand 2.ipynb"


class TestPendentesCarga(unittest.TestCase):
    def preparar(self, linhas):
        demanda = pd.DataFrame(linhas, columns=[
            "emissor_id", "clean_sku_id", "periodo_sk", "origem_linha",
            "volume_pendente_t", "plano_em_aberto", "backlog_coberto_plano", "volume_backlog_t",
        ])
        demanda["ano_mes"] = 202701
        pendentes = demanda.volume_pendente_t
        demanda["incremental"] = pendentes.clip(upper=2)
        demanda["coberto_pelo_plano"] = pendentes - demanda.incremental
        fe = demanda.volume_backlog_t.where(demanda.origem_linha.isin(["right_only", "both_fe"]), 0)
        transferido = demanda.origem_linha.eq("both_plano_prox_periodo")
        livre = demanda.plano_em_aberto + np.where(
            transferido, demanda.backlog_coberto_plano, -demanda.backlog_coberto_plano
        )
        demanda["demanda_logistica_backlog"] = pendentes + fe + livre

        contexto = dict(
            pd=pd, np=np, display=lambda *_: None, demanda=demanda.copy(),
            df_dim_sku=pd.DataFrame(dict(sku_id=["X", "Y", 1, "001"],
                                      clean_sku_id=["X", "Y", 1, "001"], carga=[25000, 20000, 18, 23])),
            df_dim_carga=pd.DataFrame(dict(cliente=[2], sku=["X"], preferencia_veiculo=[30])),
        )
        for celula in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
            codigo = "".join(celula["source"])
            if celula["cell_type"] == "code" and any(marca in codigo for marca in (
                "CHAVE_CARGA =", "def otimizar_carga(", "def validar_carga(", "def consolidar_carga(",
            )):
                exec(codigo, contexto)

        preparado = contexto["demanda"]
        pd.testing.assert_frame_equal(preparado[demanda.columns], demanda)
        np.testing.assert_allclose(preparado.plano_carga_original, livre)
        plano = contexto["df_plano_carga"]
        volumes = contexto["otimizar_carga"](plano)
        with redirect_stdout(StringIO()):
            contexto["validar_carga"](plano, volumes)
        return contexto["consolidar_carga"], preparado, plano, volumes

    def ajustar(self, linhas):
        consolidar, demanda, plano, volumes = self.preparar(linhas)
        antes = demanda.copy()
        final = consolidar(demanda, plano, volumes)
        pd.testing.assert_frame_equal(final[antes.columns], antes)
        fixo = antes.demanda_logistica_backlog - antes.plano_carga_original
        np.testing.assert_allclose(final.demanda_logistica_carga - final.plano_ajustado_carga, fixo, atol=1e-12)
        return final

    def test_chaves_independentes_com_lacunas_e_pendentes(self):
        # S2 do cliente 1 tem apenas pendentes, sem saldo para a otimização.
        final = self.ajustar([
            (1, "X", 3, "left_only", 4, 15, 0, 0),
            (2, "X", 1, "left_only", 7, 23, 0, 0),
            (1, "X", 2, "left_only", 18, 0, 0, 0),
            (1, "Y", 1, "left_only", 0, 10, 0, 0),
            (1, "X", 1, "left_only", 8, 10, 0, 0),
            (2, "X", 3, "left_only", 0, 7, 0, 0),
            (1, "Y", 3, "left_only", 3, 10, 0, 0),
        ])
        np.testing.assert_allclose(final.demanda_logistica_carga, [29, 37, 18, 20, 8, 0, 3])

    def test_fe_plano_transferido_e_rateio_na_semana_de_destino(self):
        final = self.ajustar([
            (1, "X", 1, "both", 8, 14, 4, 4),
            (1, "X", 1, "both_fe", 0, 0, 0, 4),
            (1, "X", 2, "both_plano_prox_periodo", 0, 0, 4, 0),
            (1, "X", 2, "left_only", 6, 11, 0, 0),
            (1, "X", 2, "right_only", 0, 0, 0, 5),
        ])
        # As 25 t vão para S2 e são rateadas entre as parcelas de 4 t e 11 t.
        np.testing.assert_allclose(final.demanda_logistica_carga, [8, 4, 25 * 4 / 15, 6 + 25 * 11 / 15, 5])

    def test_sku_numerico_apos_merge_e_codigo_com_zeros(self):
        final = self.ajustar([
            (1, 1.0, 1, "left_only", 0, 18, 0, 0),
            (1, 1.0, 2, "left_only", 0, 18, 0, 0),
            (1, "001", 1, "left_only", 0, 23, 0, 0),
        ])
        np.testing.assert_array_equal(final.lote_carga, [18, 18, 23])
        np.testing.assert_array_equal(final.ajuste_carga, [0, 0, 0])

    def test_carteira_sem_plano_livre(self):
        final = self.ajustar([
            (1, "X", 1, "left_only", 14, 0, 0, 0),
            (1, "X", 2, "left_only", 6, 0, 0, 0),
        ])
        np.testing.assert_array_equal(final.demanda_logistica_carga, [14, 6])

    def test_parcela_abaixo_da_tolerancia_nao_recebe_fator_da_semana(self):
        final = self.ajustar([
            (1, "X", 1, "left_only", 3, 10, 0, 0),
            (1, "X", 2, "both_plano_prox_periodo", 0, 0, 5e-7, 0),
            (1, "X", 2, "left_only", 7, 15, 0, 0),
        ])
        np.testing.assert_allclose(final.demanda_logistica_carga, [3, 5e-7, 32], atol=1e-12)

    def test_rejeita_demanda_que_ja_nao_cobre_o_pendente(self):
        consolidar, demanda, plano, volumes = self.preparar([
            (1, "X", 1, "left_only", 8, 10, 0, 0),
            (1, "X", 2, "left_only", 0, 15, 0, 0),
        ])
        demanda.loc[0, "demanda_logistica_backlog"] = 7
        with self.assertRaises(AssertionError):
            consolidar(demanda, plano, volumes)
