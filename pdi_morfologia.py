"""
Módulo 1: Processamento Digital de Imagens (PDI)
------------------------------------------------
Implementa na prática os conceitos vistos em aula:
1. Roteiro 6: Conversão de Espaço de Cores (BGR -> HSV) com cv2.cvtColor()
   e segmentação por tonalidade (Matiz, Saturação, Valor).
2. Aula 6 (Morfologia Matemática - Prof. Wedson Gomes):
   - Elemento Estruturante (cv2.getStructuringElement: Retangular, Elíptico e Cruz)
   - Erosão (cv2.erode): A (-) B
   - Dilatação (cv2.dilate): A (+) B
   - Abertura (cv2.MORPH_OPEN): (A (-) B) (+) B -> Remove ruídos externos
   - Fechamento (cv2.MORPH_CLOSE): (A (+) B) (-) B -> Fecha buracos internos de luz/sombra
   - Detecção de Contorno Morfológico (Slide 16): Beta(A) = A - (A (-) B)
   - Esqueletização Morfológica (Slides 25 e 26): União das diferenças (A (-) kB) - ((A (-) kB) o B)
"""

import cv2
import numpy as np


class ProcessadorPDI:
    def __init__(self):
        # Faixa inicial em HSV para segmentação de pele (ajustável em tempo real na interface)
        # No OpenCV: H vai de 0 a 179, S de 0 a 255, V de 0 a 255 (conforme Roteiro 6)
        self.hsv_min = np.array([0, 30, 60], dtype=np.uint8)
        self.hsv_max = np.array([25, 255, 255], dtype=np.uint8)

        # Segunda faixa do vermelho/rosa no final do cilindro HSV (160 a 179)
        self.hsv_min2 = np.array([160, 30, 60], dtype=np.uint8)
        self.hsv_max2 = np.array([179, 255, 255], dtype=np.uint8)

        # Elementos Estruturantes (Aula 6 - Slide 11)
        self.kernel_elipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.kernel_cruz = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        self.kernel_ret = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    def segmentar_hsv(self, roi_bgr: np.ndarray, mascara_auxiliar: np.ndarray = None):
        """
        Converte o recorte (ROI) da mão de BGR para HSV (Roteiro 6)
        e cria a máscara binária onde pixels relevantes = branco (255) e fundo = preto (0).
        """
        # 1. Conversão de espaço de cor BGR -> HSV (Roteiro 6 - Página 1)
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

        # 2. Segmentação por faixa de cores em HSV
        mask1 = cv2.inRange(hsv, self.hsv_min, self.hsv_max)
        mask2 = cv2.inRange(hsv, self.hsv_min2, self.hsv_max2)
        mascara_bruta = cv2.bitwise_or(mask1, mask2)

        # Se houver máscara auxiliar dos landmarks da mão, combina para evitar pegar o fundo
        if mascara_auxiliar is not None:
            mascara_bruta = cv2.bitwise_or(mascara_bruta, mascara_auxiliar)

        return hsv, mascara_bruta

    def aplicar_morfologia(self, mascara_binaria: np.ndarray):
        """
        Aplica os operadores de Morfologia Matemática da Aula 6 na máscara binária:
        - Abertura: elimina pequenos componentes (ruídos brancos no fundo)
        - Fechamento: preenche pequenos buracos no interior da mão (reflexo de luz)
        - Contorno Morfológico: Beta(A) = A - (A erodido por B) (Slide 16)
        - Esqueletização Morfológica: afinamento iterativo (Slides 25 e 26)
        """
        # 1. Abertura: A o B = (A (-) B) (+) B  (Aula 6 - Slides 19 e 20)
        abertura = cv2.morphologyEx(mascara_binaria, cv2.MORPH_OPEN, self.kernel_elipse, iterations=1)

        # 2. Fechamento: A . B = (A (+) B) (-) B  (Aula 6 - Slides 21 e 22)
        fechamento = cv2.morphologyEx(abertura, cv2.MORPH_CLOSE, self.kernel_elipse, iterations=2)

        # 3. Detecção de Contorno Morfológico: Beta(A) = A - (A (-) B)  (Aula 6 - Slides 16 e 17)
        erodida = cv2.erode(fechamento, self.kernel_cruz, iterations=1)
        contorno_morfologico = cv2.subtract(fechamento, erodida)

        # 4. Esqueletização Morfológica (Aula 6 - Slides 25 e 26)
        esqueleto = self.calcular_esqueleto(fechamento)

        return {
            "abertura": abertura,
            "fechamento": fechamento,
            "erodida": erodida,
            "contorno": contorno_morfologico,
            "esqueleto": esqueleto,
        }

    def calcular_esqueleto(self, img_binaria: np.ndarray) -> np.ndarray:
        """
        Implementa a Tabela de Operações usada na construção do esqueleto (Aula 6 - Slide 26):
        Em cada passo k:
          - Abertura da imagem erodida: (A (-) kB) o B
          - Diferença: (A (-) kB) - ((A (-) kB) o B)
          - Esqueleto = União de todas as diferenças
          - Processo acaba quando a erosão fica vazia.
        """
        # Reduz para 96x96 para manter 60 FPS na webcam durante as iterações e depois redimensiona
        h, w = img_binaria.shape[:2]
        pequena = cv2.resize(img_binaria, (96, 96), interpolation=cv2.INTER_NEAREST)
        _, temp = cv2.threshold(pequena, 127, 255, cv2.THRESH_BINARY)

        esqueleto = np.zeros(temp.shape, np.uint8)
        kernel = self.kernel_cruz

        max_iter = 45
        for _ in range(max_iter):
            erodida = cv2.erode(temp, kernel)
            aberta = cv2.morphologyEx(temp, cv2.MORPH_OPEN, kernel)
            diferenca = cv2.subtract(temp, aberta)
            esqueleto = cv2.bitwise_or(esqueleto, diferenca)
            temp = erodida.copy()
            if cv2.countNonZero(temp) == 0:
                break

        return cv2.resize(esqueleto, (w, h), interpolation=cv2.INTER_NEAREST)
