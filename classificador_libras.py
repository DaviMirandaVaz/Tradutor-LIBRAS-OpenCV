"""
Módulo 2: Classificador Completo de LIBRAS — Todas as 26 Letras (A–Z)
---------------------------------------------------------------------
Suporta o Alfabeto Datilológico completo de LIBRAS (A até Z) + comandos (ESPACO, APAGAR):
- Letras estáticas verticais: A, B, C, D, E, F, G, I, L, O, R, S, T, U, V, W, X, Y
- Letras orientadas (para baixo / horizontal): M, N, P, Q
- Letras com movimento (rastreamento de trajetória em janela deslizante): H, J, K, Z
- Aprendizado instantâneo KNN (tecla T) salvo em sinais_personalizados.json
- Modo 100% OpenCV Puro (Convex Hull + Defeitos de Convexidade da máscara morfológica)
"""

from collections import deque
import json
import math
import os
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np


class ClassificadorLibras:
    def __init__(self, caminho_banco: str = "sinais_personalizados.json"):
        self.caminho_banco = caminho_banco
        self.sinais_custom: Dict[str, List[List[float]]] = {}
        self.carregar_sinais()

        # Histórico de trajetórias para letras dinâmicas de LIBRAS (J, Z, H, K)
        # Guarda (x_indicador, y_indicador, x_minimo, y_minimo, x_pulso, y_pulso, escala)
        self.historico: Deque[Tuple[int, int, int, int, int, int, float]] = deque(maxlen=26)
        self.trilha_ativa: List[Tuple[int, int]] = []
        self.cor_trilha: Tuple[int, int, int] = (0, 230, 255)
        self._hold_dinamico_letra: Optional[str] = None
        self._hold_dinamico_frames: int = 0

    def carregar_sinais(self):
        if os.path.exists(self.caminho_banco):
            try:
                with open(self.caminho_banco, "r", encoding="utf-8") as f:
                    self.sinais_custom = json.load(f)
            except Exception:
                self.sinais_custom = {}

    def salvar_sinais(self):
        with open(self.caminho_banco, "w", encoding="utf-8") as f:
            json.dump(self.sinais_custom, f, ensure_ascii=False, indent=2)

    def limpar_historico(self):
        self.historico.clear()
        self.trilha_ativa = []
        self._hold_dinamico_letra = None
        self._hold_dinamico_frames = 0

    @staticmethod
    def normalizar_landmarks(lm_list: List[Tuple[int, int]]) -> List[float]:
        """Normaliza os 21 pontos em relação ao pulso (0) e ao tamanho da mão."""
        if len(lm_list) < 21:
            return []
        base_x, base_y = lm_list[0][0], lm_list[0][1]
        coords = []
        max_dist = 1.0
        for x, y in lm_list[:21]:
            dx = x - base_x
            dy = y - base_y
            dist = math.hypot(dx, dy)
            if dist > max_dist:
                max_dist = dist
            coords.append((dx, dy))

        vetor = []
        for dx, dy in coords:
            vetor.append(round(dx / max_dist, 4))
            vetor.append(round(dy / max_dist, 4))
        return vetor

    def cadastrar_sinal(self, nome_sinal: str, lm_list: List[Tuple[int, int]]) -> bool:
        """Grava o gesto atual no banco JSON para reconhecimento instantâneo."""
        vetor = self.normalizar_landmarks(lm_list)
        if not vetor:
            return False
        nome = nome_sinal.strip().upper()
        if not nome:
            return False
        if nome not in self.sinais_custom:
            self.sinais_custom[nome] = []
        self.sinais_custom[nome].append(vetor)
        self.sinais_custom[nome] = self.sinais_custom[nome][-15:]
        self.salvar_sinais()
        return True

    def buscar_sinal_personalizado(
        self, lm_list: List[Tuple[int, int]], limiar: float = 0.42
    ) -> Tuple[Optional[str], float]:
        """Compara a mão atual com sinais cadastrados via distância Euclidiana (KNN)."""
        if not self.sinais_custom:
            return None, 0.0
        vetor_atual = self.normalizar_landmarks(lm_list)
        if not vetor_atual:
            return None, 0.0

        v_np = np.array(vetor_atual, dtype=np.float32)
        melhor_nome = None
        menor_dist = float("inf")

        for nome, amostras in self.sinais_custom.items():
            for amostra in amostras:
                if len(amostra) != len(vetor_atual):
                    continue
                dist = float(np.linalg.norm(v_np - np.array(amostra, dtype=np.float32)))
                if dist < menor_dist:
                    menor_dist = dist
                    melhor_nome = nome

        if melhor_nome is not None and menor_dist <= limiar:
            confianca = max(0.55, min(0.99, 1.0 - (menor_dist / (limiar * 1.6))))
            return melhor_nome, confianca
        return None, 0.0

    @staticmethod
    def _dist(p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def _razao_retidao(self, lm_list: List[Tuple[int, int]], mcp: int, pip: int, dip: int, ponta: int) -> float:
        """
        Mede o quão reto (esticado) o dedo está (de 0.0 dobrado até 1.0 totalmente reto).
        Diferencia dedos retos (B, V, W) de dedos curvados em arco/garra (C, E, O, X).
        """
        caminho = (
            self._dist(lm_list[mcp], lm_list[pip])
            + self._dist(lm_list[pip], lm_list[dip])
            + self._dist(lm_list[dip], lm_list[ponta])
        )
        if caminho < 1e-5:
            return 0.0
        return self._dist(lm_list[mcp], lm_list[ponta]) / caminho

    def detectar_dedos_levantados(self, lm_list: List[Tuple[int, int]]) -> List[int]:
        """
        Retorna [polegar, indicador, medio, anelar, minimo] onde 1 = dedo esticado para cima.
        """
        if len(lm_list) < 21:
            return [0, 0, 0, 0, 0]

        escala = max(1.0, self._dist(lm_list[0], lm_list[9]))
        dedos = []

        # Polegar esticado lateralmente
        dist_ponta_min = self._dist(lm_list[4], lm_list[17])
        dist_art_min = self._dist(lm_list[3], lm_list[17])
        dist_ind_min = self._dist(lm_list[5], lm_list[17])
        if dist_ponta_min > dist_art_min + 0.12 * escala and dist_ponta_min > dist_ind_min + 0.14 * escala:
            dedos.append(1)
        else:
            dedos.append(0)

        # 4 dedos (Indicador=8, Médio=12, Anelar=16, Mínimo=20) esticados e apontando para cima
        for ponta, dip, pip, mcp in [(8, 7, 6, 5), (12, 11, 10, 9), (16, 15, 14, 13), (20, 19, 18, 17)]:
            dist_ok = self._dist(lm_list[ponta], lm_list[mcp]) > 0.68 * escala
            retidao_ok = self._razao_retidao(lm_list, mcp, pip, dip, ponta) > 0.87
            para_cima = (
                lm_list[ponta][1] < lm_list[pip][1] - 0.10 * escala
                and lm_list[ponta][1] < lm_list[dip][1] - 0.02 * escala
            )
            dedos.append(1 if (dist_ok and retidao_ok and para_cima) else 0)

        return dedos

    def detectar_dedos_para_baixo(self, lm_list: List[Tuple[int, int]]) -> List[int]:
        """
        Retorna [indicador, medio, anelar, minimo] onde 1 = dedo esticado apontando PARA BAIXO.
        Usado para reconhecer M (3 dedos p/ baixo), N (2 dedos p/ baixo) e Q (1 dedo p/ baixo).
        """
        if len(lm_list) < 21:
            return [0, 0, 0, 0]
        escala = max(1.0, self._dist(lm_list[0], lm_list[9]))
        baixo = []
        for ponta, pip, mcp in [(8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)]:
            dist_reto = self._dist(lm_list[ponta], lm_list[mcp]) > 0.62 * escala
            descendo = (
                lm_list[ponta][1] > lm_list[pip][1] + 0.06 * escala
                and lm_list[pip][1] > lm_list[mcp][1] + 0.04 * escala
            )
            baixo.append(1 if (dist_reto and descendo) else 0)
        return baixo

    def detectar_dedos_horizontais(self, lm_list: List[Tuple[int, int]]) -> List[int]:
        """
        Retorna [indicador, medio, anelar, minimo] onde 1 = dedo esticado na HORIZONTAL.
        Usado principalmente para a letra P em LIBRAS.
        """
        if len(lm_list) < 21:
            return [0, 0, 0, 0]
        escala = max(1.0, self._dist(lm_list[0], lm_list[9]))
        horiz = []
        for ponta, pip, mcp in [(8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)]:
            dx = abs(lm_list[ponta][0] - lm_list[mcp][0])
            dy = abs(lm_list[ponta][1] - lm_list[mcp][1])
            dist_reto = self._dist(lm_list[ponta], lm_list[mcp]) > 0.58 * escala
            horiz.append(1 if (dist_reto and dx > 1.15 * dy) else 0)
        return horiz

    def _detectar_movimento_z(self) -> bool:
        """
        Detecta o desenho do 'Z' no ar feito pela ponta do dedo indicador (lm[8]):
        Verifica deslocamento lateral com pelo menos 2 inversões de direção em X
        (zigue-zague) acompanhado de descida em Y.
        """
        if len(self.historico) < 12:
            return False
        pts = [(h[0], h[1]) for h in self.historico]
        escala = max(1.0, self.historico[-1][6])

        # Simplifica passos com limiar para ignorar tremores pequenos da mão
        direcoes_x = []
        ultimo_x = pts[0][0]
        min_passo = max(8.0, 0.14 * escala)
        for x, _ in pts[1:]:
            dx = x - ultimo_x
            if abs(dx) >= min_passo:
                d = 1 if dx > 0 else -1
                if not direcoes_x or direcoes_x[-1] != d:
                    direcoes_x.append(d)
                ultimo_x = x

        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        amp_x = max(xs) - min(xs)
        amp_y = max(ys) - min(ys)

        # Um 'Z' tem pelo menos 3 segmentos horizontais (ex: direita -> esquerda -> direita)
        return len(direcoes_x) >= 3 and amp_x > 0.55 * escala and amp_y > 0.25 * escala

    def _detectar_movimento_j(self) -> bool:
        """
        Detecta o movimento curvo do 'J' feito com o dedo mínimo (lm[20]):
        Desce no eixo Y e faz a curva lateral no eixo X.
        """
        if len(self.historico) < 10:
            return False
        pts = [(h[2], h[3]) for h in self.historico][-16:]
        escala = max(1.0, self.historico[-1][6])

        ys = [p[1] for p in pts]
        xs = [p[0] for p in pts]
        dy_total = max(ys) - min(ys)
        dx_total = max(xs) - min(xs)

        # Verifica que houve descida significativa seguida de curva lateral
        y_pico_idx = int(np.argmax(ys))
        desceu_antes_curvar = (ys[y_pico_idx] - ys[0]) > 0.30 * escala
        curvou_lateral = dx_total > 0.32 * escala
        return dy_total > 0.40 * escala and curvou_lateral and desceu_antes_curvar

    def _detectar_movimento_hk(self) -> str:
        """
        Diferencia o movimento do K (impulso vertical para cima) do H (giro/movimento lateral).
        """
        if len(self.historico) < 8:
            return ""
        pts = [(h[4], h[5]) for h in self.historico][-12:]
        escala = max(1.0, self.historico[-1][6])
        dx = abs(pts[-1][0] - pts[0][0])
        dy = pts[0][1] - pts[-1][1]  # Positivo = subindo na tela
        if dy > 0.30 * escala and dy > dx * 1.2:
            return "K"
        if dx > 0.28 * escala:
            return "H"
        return ""

    def classificar_por_landmarks(self, lm_list: List[Tuple[int, int]]) -> Tuple[str, float, List[int]]:
        """
        Classifica todas as 26 letras do Alfabeto de LIBRAS (A–Z) + ESPACO e APAGAR.
        Retorna: (letra_ou_sinal, confianca, dedos_levantados)
        """
        if len(lm_list) < 21:
            self.trilha_ativa = []
            return "---", 0.0, [0, 0, 0, 0, 0]

        # Escala de referência da mão (pulso 0 até base do dedo médio 9)
        escala = max(1.0, self._dist(lm_list[0], lm_list[9]))

        # Atualiza histórico de movimento para letras dinâmicas (J, Z, H, K)
        self.historico.append((
            lm_list[8][0], lm_list[8][1],
            lm_list[20][0], lm_list[20][1],
            lm_list[0][0], lm_list[0][1],
            escala,
        ))

        dedos = self.detectar_dedos_levantados(lm_list)
        baixo = self.detectar_dedos_para_baixo(lm_list)
        horiz = self.detectar_dedos_horizontais(lm_list)

        # 1. Prioridade para sinais personalizados gravados pelo usuário na tecla T
        custom_nome, custom_conf = self.buscar_sinal_personalizado(lm_list)
        if custom_nome is not None:
            self.trilha_ativa = []
            return custom_nome, custom_conf, dedos

        # Se acabou de completar uma letra dinâmica (J ou Z), segura por alguns frames para confirmar fácil
        if self._hold_dinamico_frames > 0 and self._hold_dinamico_letra:
            self._hold_dinamico_frames -= 1
            return self._hold_dinamico_letra, 0.95, dedos

        # Distâncias normalizadas entre pontos anatômicos
        d_pol_ind = self._dist(lm_list[4], lm_list[8]) / escala
        d_pol_med = self._dist(lm_list[4], lm_list[12]) / escala
        d_pol_pip_ind = self._dist(lm_list[4], lm_list[6]) / escala
        d_pol_pip_med = self._dist(lm_list[4], lm_list[10]) / escala
        d_pol_mcp_ind = self._dist(lm_list[4], lm_list[5]) / escala
        d_pol_mcp_med = self._dist(lm_list[4], lm_list[9]) / escala
        d_pol_mcp_min = self._dist(lm_list[4], lm_list[17]) / escala
        d_ind_med = self._dist(lm_list[8], lm_list[12]) / escala
        d_pip_ind_min = self._dist(lm_list[6], lm_list[17]) / escala

        polegar, indicador, medio, anelar, minimo = dedos
        ind_b, med_b, ane_b, min_b = baixo
        ind_h, med_h, ane_h, min_h = horiz

        # Limpa trilha se não estiver em pose de I/J ou D/Z
        self.trilha_ativa = []

        # =====================================================================
        # BLOCO 1: LETRAS ORIENTADAS PARA BAIXO — M, N, Q (LIBRAS)
        # =====================================================================
        if ind_b and med_b and ane_b and not min_b:
            return "M", 0.94, dedos

        if ind_b and med_b and not ane_b and not min_b:
            return "N", 0.94, dedos

        if ind_b and not med_b and not ane_b and not min_b:
            return "Q", 0.93, dedos

        # =====================================================================
        # BLOCO 2: LETRA ORIENTADA NA HORIZONTAL — P (LIBRAS)
        # Indicador e médio na horizontal, anelar e mínimo fechados
        # =====================================================================
        if ind_h and not ane_h and not min_h and not anelar and not minimo:
            if med_h or (self._dist(lm_list[12], lm_list[9]) > 0.50 * escala and d_pol_pip_med < 0.65):
                return "P", 0.93, dedos

        # =====================================================================
        # BLOCO 3: DEDO MÍNIMO LEVANTADO — I (estático) vs J (movimento curvo)
        # =====================================================================
        if not polegar and not indicador and not medio and not anelar and minimo:
            self.trilha_ativa = [(h[2], h[3]) for h in self.historico][-16:]
            self.cor_trilha = (255, 190, 0)
            if self._detectar_movimento_j():
                self._hold_dinamico_letra = "J"
                self._hold_dinamico_frames = 18
                return "J", 0.95, dedos
            return "I", 0.96, dedos

        # =====================================================================
        # BLOCO 4: POLEGAR + MÍNIMO — Y (Hang loose)
        # =====================================================================
        if polegar and not indicador and not medio and not anelar and minimo:
            return "Y", 0.96, dedos

        # =====================================================================
        # BLOCO 5: COMANDO APAGAR — Polegar + Indicador + Mínimo ("Rock")
        # =====================================================================
        if polegar and indicador and not medio and not anelar and minimo:
            return "APAGAR", 0.94, dedos

        # =====================================================================
        # BLOCO 6: MÉDIO + ANELAR + MÍNIMO LEVANTADOS — F vs T (LIBRAS!)
        # Em LIBRAS:
        #   F = indicador dobrado e polegar encostado POR FORA do indicador
        #   T = indicador dobrado e polegar passando POR DENTRO (entre ind. e médio)
        # =====================================================================
        if medio and anelar and minimo and not indicador:
            # Polegar mais próximo da base do médio/mínimo do que o indicador => T (por dentro)
            if d_pol_mcp_med < d_pol_mcp_ind * 0.92 or d_pol_mcp_min < d_pip_ind_min - 0.05:
                return "T", 0.93, dedos
            return "F", 0.94, dedos

        # =====================================================================
        # BLOCO 7: 4 OU 5 DEDOS LEVANTADOS — B e ESPAÇO
        # =====================================================================
        if not polegar and indicador and medio and anelar and minimo:
            return "B", 0.95, dedos

        if polegar and indicador and medio and anelar and minimo:
            if d_ind_med > 0.28:
                return "ESPACO", 0.92, dedos
            return "B", 0.90, dedos

        # =====================================================================
        # BLOCO 8: 3 DEDOS LEVANTADOS — W
        # =====================================================================
        if indicador and medio and anelar and not minimo:
            return "W", 0.95, dedos

        # =====================================================================
        # BLOCO 9: INDICADOR + MÉDIO LEVANTADOS — R, H, K, U, V
        # =====================================================================
        if indicador and medio and not anelar and not minimo:
            # 9.1 R: Indicador e médio cruzados
            base_diff = lm_list[5][0] - lm_list[9][0]
            tip_diff = lm_list[8][0] - lm_list[12][0]
            if base_diff * tip_diff < 0 or d_ind_med < 0.13:
                return "R", 0.92, dedos

            # 9.2 H e K (LIBRAS): Polegar encaixado entre indicador e médio (próximo ao PIP 10/6)
            polegar_no_meio = (
                d_pol_pip_med < 0.44
                or (lm_list[4][1] < (lm_list[5][1] + lm_list[6][1]) * 0.55 and d_pol_pip_ind < 0.48)
            )
            if polegar_no_meio:
                # Mede inclinação dos próprios dedos (H inclina/gira; K aponta reto para cima)
                vx = abs(lm_list[12][0] - lm_list[9][0])
                vy = max(1.0, lm_list[9][1] - lm_list[12][1])
                inclinacao = vx / vy
                mov = self._detectar_movimento_hk()
                if mov == "H" or inclinacao > 0.36:
                    return "H", 0.91, dedos
                return "K", 0.92, dedos

            # 9.3 U vs V: distância entre indicador e médio
            if d_ind_med < 0.27:
                return "U", 0.94, dedos
            return "V", 0.95, dedos

        # =====================================================================
        # BLOCO 10: APENAS INDICADOR LEVANTADO — Z (dinâmico), L, G, D
        # =====================================================================
        if indicador and not medio and not anelar and not minimo:
            self.trilha_ativa = [(h[0], h[1]) for h in self.historico][-22:]
            self.cor_trilha = (0, 230, 255)

            # 10.1 Z: Trajetória em zigue-zague no ar com o indicador
            if self._detectar_movimento_z():
                self._hold_dinamico_letra = "Z"
                self._hold_dinamico_frames = 20
                return "Z", 0.95, dedos

            # 10.2 L: Polegar bem aberto formando ~90° com o indicador
            if polegar and d_pol_mcp_ind > 0.62 and d_pol_pip_ind > 0.62:
                return "L", 0.96, dedos

            # 10.3 G (LIBRAS): Polegar reto encostado na lateral do indicador (sem tocar o médio)
            if d_pol_pip_ind < 0.52 and d_pol_med > 0.42:
                return "G", 0.91, dedos

            # 10.4 D (LIBRAS): Indicador para cima e polegar tocando o dedo médio em anel
            return "D", 0.93, dedos

        # =====================================================================
        # BLOCO 11: MÃO FECHADA OU CURVADA — X, O, A, C, E, S
        # =====================================================================
        if not indicador and not medio and not anelar and not minimo:
            # 11.1 X (LIBRAS): Indicador dobrado em GANCHO (PIP 6 mais alto que os outros PIPs)
            pip_ind_alto = (
                lm_list[6][1] < lm_list[10][1] - 0.14 * escala
                and lm_list[6][1] < lm_list[14][1] - 0.14 * escala
                and lm_list[8][1] > lm_list[6][1] - 0.04 * escala
            )
            if pip_ind_alto and d_pol_ind > 0.35:
                return "X", 0.92, dedos

            # 11.2 O: Pontas do polegar, indicador e médio unidas em círculo fechado
            if d_pol_ind < 0.36 and d_pol_med < 0.46:
                return "O", 0.93, dedos

            # Verifica se os 4 dedos estão completamente dobrados na palma (punho fechado: A ou S)
            punho_fechado = (
                lm_list[8][1] > lm_list[6][1] + 0.08 * escala
                and lm_list[12][1] > lm_list[10][1] + 0.08 * escala
                and lm_list[16][1] > lm_list[14][1] + 0.08 * escala
            )

            # 11.3 A: Punho fechado com polegar reto ao lado do indicador
            if punho_fechado and (polegar or (d_pol_mcp_min > 0.86 and lm_list[4][1] < lm_list[3][1])):
                return "A", 0.92, dedos

            # 11.4 S: Punho totalmente fechado com polegar cruzado na frente
            if punho_fechado:
                return "S", 0.91, dedos

            # 11.5 C: Dedos curvados formando arco aberto em C (polegar aberto em oposição)
            if d_pol_mcp_min > 0.78 and 0.36 <= d_pol_ind <= 0.95 and 0.36 <= d_pol_med <= 0.95:
                return "C", 0.89, dedos

            # 11.6 E: Dedos dobrados em garra com polegar recolhido na palma
            return "E", 0.88, dedos

        return "---", 0.0, dedos

    def classificar_por_morfologia_opencv(
        self, mascara_fechamento: np.ndarray
    ) -> Tuple[str, float, int, Optional[np.ndarray]]:
        """
        Modo 100% OpenCV Clássico (Roteiro 6 + Aula 6):
        Usa apenas a máscara binária pós-Abertura e Fechamento Morfológico,
        encontra o maior contorno, calcula o Convex Hull e conta os Defeitos de Convexidade.
        """
        contornos, _ = cv2.findContours(mascara_fechamento, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contornos:
            return "---", 0.0, 0, None

        maior_contorno = max(contornos, key=cv2.contourArea)
        area = cv2.contourArea(maior_contorno)
        if area < 1500:
            return "---", 0.0, 0, None

        hull_pontos = cv2.convexHull(maior_contorno)
        area_hull = max(1.0, cv2.contourArea(hull_pontos))
        solidez = area / area_hull

        hull_indices = cv2.convexHull(maior_contorno, returnPoints=False)
        vales = 0
        if hull_indices is not None and len(hull_indices) > 3 and len(maior_contorno) > 3:
            try:
                defeitos = cv2.convexityDefects(maior_contorno, hull_indices)
                if defeitos is not None:
                    for i in range(defeitos.shape[0]):
                        s, e, f, d = defeitos[i, 0]
                        inicio = tuple(maior_contorno[s][0])
                        fim = tuple(maior_contorno[e][0])
                        fundo = tuple(maior_contorno[f][0])

                        a = self._dist(inicio, fim)
                        b = self._dist(inicio, fundo)
                        c = self._dist(fim, fundo)
                        if b * c == 0:
                            continue
                        cos_ang = max(-1.0, min(1.0, (b * b + c * c - a * a) / (2 * b * c)))
                        angulo = math.degrees(math.acos(cos_ang))
                        profundidade = d / 256.0
                        if angulo <= 85 and profundidade > 20:
                            vales += 1
            except cv2.error:
                pass

        if vales == 0:
            if solidez > 0.84:
                return "A", 0.82, 0, maior_contorno
            return "D", 0.78, 1, maior_contorno
        elif vales == 1:
            return "V", 0.85, 2, maior_contorno
        elif vales == 2:
            return "W", 0.85, 3, maior_contorno
        elif vales == 3:
            return "B", 0.86, 4, maior_contorno
        else:
            return "ESPACO", 0.88, 5, maior_contorno
