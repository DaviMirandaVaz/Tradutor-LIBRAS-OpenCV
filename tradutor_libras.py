"""
Módulo 3: Interface Principal - Tradutor de LIBRAS em Tempo Real (OpenCV + CVZone + PDI)
----------------------------------------------------------------------------------------
Disciplina: Computação Gráfica / Processamento Digital de Imagens (8º BCC - IFSULDEMINAS)
Prof. Wedson Gomes

Funcionalidades:
1. Captura ao vivo da webcam (ou modo de demonstração interativo se não houver webcam).
2. Rastreamento da mão com 21 pontos (CVZone / MediaPipe) + Caixa de Região de Interesse (ROI).
3. Painel Lateral de Processamento Digital de Imagens (PDI) mostrando ao vivo:
   - Conversão BGR -> HSV e Máscara de Cor (Roteiro 6)
   - Abertura + Fechamento Morfológico (Aula 6 - Slides 18 a 24)
   - Detecção de Contorno Morfológico: Beta(A) = A - (A (-) B) (Aula 6 - Slide 16)
   - Esqueletização Morfológica (Aula 6 - Slides 25 e 26)
4. Tradutor Datilológico de LIBRAS com barra de progresso para formar palavras e frases:
   - Segure uma letra por ~1.0 segundo para adicioná-la à palavra/frase.
   - Gesto "ESPACO" (5 dedos abertos) adiciona espaço.
   - Gesto "APAGAR" (polegar, indicador e mínimo levantados) apaga a última letra.
5. Modo "Treinar Novo Sinal ao Vivo" (Tecla T):
   - Permite gravar qualquer letra ou palavra personalizada na hora durante a apresentação!
"""

import os
import threading
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from classificador_libras import ClassificadorLibras
from pdi_morfologia import ProcessadorPDI

# Tentativa de carregar síntese de voz offline (pyttsx3)
try:
    import pyttsx3
    HAS_TTS = True
except Exception:
    HAS_TTS = False


def falar_texto_assincrono(texto: str):
    """Fala a frase formada em voz alta sem travar o loop de vídeo do OpenCV."""
    if not HAS_TTS or not texto.strip():
        return

    def _worker():
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 170)
            engine.say(texto)
            engine.runAndWait()
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True).start()


class RastreadorMao:
    """
    Encapsula a detecção dos 21 pontos da mão compatível com:
    - MediaPipe Solutions (mp.solutions.hands / CVZone)
    - MediaPipe Tasks API (mp.tasks.vision.HandLandmarker)
    - Fallback OpenCV Puro (HSV + Morfologia Matemática da Aula 6)
    """

    def __init__(self):
        self.modo = "opencv_puro"
        self.mp_hands = None
        self.hands = None
        self.landmarker = None

        # 1. Tenta MediaPipe Solutions clássico (usado pelo CVZone)
        try:
            import mediapipe as mp
            if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
                self.mp_hands = mp.solutions.hands
                self.hands = self.mp_hands.Hands(
                    static_image_mode=False,
                    max_num_hands=1,
                    min_detection_confidence=0.65,
                    min_tracking_confidence=0.6,
                )
                self.modo = "mediapipe_solutions"
                return
        except Exception:
            pass

        # 2. Tenta MediaPipe Tasks API (versões recentes Python 3.12)
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
            if os.path.exists(model_path):
                base_options = mp_python.BaseOptions(model_asset_path=model_path)
                options = mp_vision.HandLandmarkerOptions(
                    base_options=base_options,
                    num_hands=1,
                    min_hand_detection_confidence=0.6,
                    min_hand_presence_confidence=0.6,
                    min_tracking_confidence=0.5,
                )
                self.landmarker = mp_vision.HandLandmarker.create_from_options(options)
                self.modo = "mediapipe_tasks"
                return
        except Exception:
            pass

    def detectar(self, frame_bgr: np.ndarray) -> Tuple[List[Tuple[int, int]], Optional[Tuple[int, int, int, int]]]:
        """
        Retorna:
          - lm_list: lista com 21 tuplas (x, y) em pixels
          - bbox: (x1, y1, x2, y2) da caixa delimitadora da mão
        """
        h, w = frame_bgr.shape[:2]
        lm_list: List[Tuple[int, int]] = []

        if self.modo == "mediapipe_solutions" and self.hands is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            res = self.hands.process(rgb)
            if res.multi_hand_landmarks:
                hand_lms = res.multi_hand_landmarks[0]
                for lm in hand_lms.landmark:
                    lm_list.append((int(lm.x * w), int(lm.y * h)))

        elif self.modo == "mediapipe_tasks" and self.landmarker is not None:
            import mediapipe as mp
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = self.landmarker.detect(mp_image)
            if res.hand_landmarks:
                hand_lms = res.hand_landmarks[0]
                for lm in hand_lms:
                    lm_list.append((int(lm.x * w), int(lm.y * h)))

        if not lm_list:
            return [], None

        xs = [p[0] for p in lm_list]
        ys = [p[1] for p in lm_list]
        pad = 28
        x1 = max(0, min(xs) - pad)
        y1 = max(0, min(ys) - pad)
        x2 = min(w, max(xs) + pad)
        y2 = min(h, max(ys) + pad)
        return lm_list, (x1, y1, x2, y2)


# Conexões anatômicas dos 21 pontos da mão (estilo CVZone)
CONEXOES_MAO = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Polegar
    (0, 5), (5, 6), (6, 7), (7, 8),        # Indicador
    (5, 9), (9, 10), (10, 11), (11, 12),   # Médio
    (9, 13), (13, 14), (14, 15), (15, 16), # Anelar
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)  # Mínimo e palma
]


def desenhar_mao_cvzone(img: np.ndarray, lm_list: List[Tuple[int, int]], bbox: Tuple[int, int, int, int]):
    """Desenha as conexões, articulações e caixa delimitadora com cantos estilo CVZone."""
    for i, j in CONEXOES_MAO:
        if i < len(lm_list) and j < len(lm_list):
            cv2.line(img, lm_list[i], lm_list[j], (0, 230, 118), 2, cv2.LINE_AA)

    for idx, (x, y) in enumerate(lm_list):
        cor = (255, 82, 82) if idx in (4, 8, 12, 16, 20) else (255, 255, 255)
        raio = 6 if idx in (4, 8, 12, 16, 20) else 4
        cv2.circle(img, (x, y), raio, cor, cv2.FILLED, cv2.LINE_AA)
        cv2.circle(img, (x, y), raio + 1, (30, 30, 30), 1, cv2.LINE_AA)

    if bbox:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 1)
        # Cantos reforçados estilo cvzone.cornerRect
        l = min(22, (x2 - x1) // 4, (y2 - y1) // 4)
        cor_canto = (255, 0, 255)
        esp = 3
        for cx, cy, dx, dy in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
            cv2.line(img, (cx, cy), (cx + dx * l, cy), cor_canto, esp)
            cv2.line(img, (cx, cy), (cx, cy + dy * l), cor_canto, esp)


def criar_mascara_landmarks(roi_shape: Tuple[int, int, int], lm_list: List[Tuple[int, int]], bbox: Tuple[int, int, int, int]) -> np.ndarray:
    """
    Cria uma máscara auxiliar suave da silhueta da mão na ROI para que a demonstração
    dos operadores morfológicos (Abertura, Fechamento, Contorno e Esqueleto) fique nítida
    mesmo sob iluminação difícil.
    """
    h, w = roi_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    x1, y1, _, _ = bbox
    pts_local = [(max(0, min(w - 1, x - x1)), max(0, min(h - 1, y - y1))) for x, y in lm_list]

    # Desenha a palma como polígono preenchido
    indices_palma = [0, 1, 5, 9, 13, 17]
    if all(i < len(pts_local) for i in indices_palma):
        poly_palma = np.array([pts_local[i] for i in indices_palma], dtype=np.int32)
        cv2.fillConvexPoly(mask, poly_palma, 255)

    # Desenha os dedos com espessura proporcional à ROI
    espessura = max(10, min(w, h) // 11)
    for i, j in CONEXOES_MAO:
        if i < len(pts_local) and j < len(pts_local):
            cv2.line(mask, pts_local[i], pts_local[j], 255, espessura)

    return mask


def montar_painel_pdi(
    roi_bgr: np.ndarray,
    mascara_hsv: np.ndarray,
    resultados_morf: dict,
    largura_painel: int = 340,
    altura_total: int = 540,
) -> np.ndarray:
    """
    Monta o painel lateral direito mostrando ao vivo as 4 etapas da disciplina:
      1. Segmentação de Cor HSV (Roteiro 6)
      2. Abertura + Fechamento Morfológico (Aula 6 - Slides 18-24)
      3. Contorno Morfológico: Beta(A) = A - (A (-) B) (Aula 6 - Slide 16)
      4. Esqueletização Morfológica (Aula 6 - Slides 25-26)
    """
    painel = np.full((altura_total, largura_painel, 3), (24, 26, 32), dtype=np.uint8)

    cv2.putText(painel, "PAINEL PDI (AULA 6 & ROTEIRO 6)", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 230, 255), 2, cv2.LINE_AA)
    cv2.line(painel, (14, 38), (largura_painel - 14, 38), (70, 75, 90), 1)

    # Grade 2x2 de miniaturas (145 x 145 cada)
    tam = 144
    fechamento_bgr = cv2.cvtColor(resultados_morf["fechamento"], cv2.COLOR_GRAY2BGR)
    hsv_bgr = cv2.cvtColor(mascara_hsv, cv2.COLOR_GRAY2BGR)

    # Coloriza contorno morfológico em verde neon e esqueleto em ciano para destaque visual
    contorno_cor = np.zeros((roi_bgr.shape[0], roi_bgr.shape[1], 3), dtype=np.uint8)
    contorno_cor[resultados_morf["contorno"] > 0] = (0, 255, 128)

    esqueleto_cor = np.zeros((roi_bgr.shape[0], roi_bgr.shape[1], 3), dtype=np.uint8)
    # Fundo suave com a mão fechada escurecida + esqueleto brilhante por cima
    esqueleto_cor[resultados_morf["fechamento"] > 0] = (45, 45, 55)
    esqueleto_cor[resultados_morf["esqueleto"] > 0] = (0, 215, 255)

    quadros = [
        ("1. Mascara HSV (Roteiro 6)", hsv_bgr),
        ("2. Abertura + Fechamento", fechamento_bgr),
        ("3. Contorno: A - (A (-) B)", contorno_cor),
        ("4. Esqueletizacao (Slide 26)", esqueleto_cor),
    ]

    posicoes = [
        (16, 56),
        (178, 56),
        (16, 238),
        (178, 238),
    ]

    for (titulo, img_q), (px, py) in zip(quadros, posicoes):
        cv2.putText(painel, titulo, (px, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (210, 215, 225), 1, cv2.LINE_AA)
        mini = cv2.resize(img_q, (tam, tam), interpolation=cv2.INTER_NEAREST)
        painel[py : py + tam, px : px + tam] = mini
        cv2.rectangle(painel, (px, py), (px + tam, py + tam), (90, 100, 120), 1)

    # Resumo das Fórmulas da Aula 6 e atalhos na parte inferior do painel
    y_info = 408
    cv2.line(painel, (14, y_info - 14), (largura_painel - 14, y_info - 14), (70, 75, 90), 1)
    textos = [
        "ATALHOS DO TECLADO (ALFABETO A-Z):",
        "[H] Abrir/Fechar Colinha A-Z na tela",
        "[T] Treinar/ajustar qualquer sinal",
        "[ESPACO] Espaco   [BACKSPACE] Apagar",
        "[C] Limpar frase  [V] Falar frase (Voz)",
        "[M] Alternar: IA+PDI / OpenCV Puro",
        "[Q ou ESC] Sair do programa",
    ]
    for i, linha in enumerate(textos):
        cor = (0, 230, 255) if i == 0 else (185, 195, 205)
        esp = 2 if i == 0 else 1
        cv2.putText(painel, linha, (14, y_info + i * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, cor, esp, cv2.LINE_AA)

    return painel


def desenhar_trilha_movimento(img: np.ndarray, trilha: List[Tuple[int, int]], cor: Tuple[int, int, int]):
    """Desenha um rastro luminoso da ponta do dedo para visualizar o desenho de J e Z no ar."""
    if len(trilha) < 2:
        return
    total = len(trilha)
    for i in range(1, total):
        espessura = max(1, int(5 * (i / total)))
        fator = 0.35 + 0.65 * (i / total)
        cor_grad = (int(cor[0] * fator), int(cor[1] * fator), int(cor[2] * fator))
        cv2.line(img, trilha[i - 1], trilha[i], cor_grad, espessura, cv2.LINE_AA)


def desenhar_overlay_ajuda_az(img: np.ndarray):
    """Sobrepõe uma colinha rápida com todas as 26 letras de LIBRAS (A-Z) no vídeo."""
    overlay = img.copy()
    cv2.rectangle(overlay, (14, 68), (626, 470), (16, 18, 24), cv2.FILLED)
    cv2.addWeighted(overlay, 0.90, img, 0.10, 0, img)
    cv2.rectangle(img, (14, 68), (626, 470), (0, 230, 255), 2)

    cv2.putText(img, "COLINHA ALFABETO LIBRAS (A-Z) - APERTE [H] PARA FECHAR", (26, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 230, 255), 2, cv2.LINE_AA)
    cv2.line(img, (24, 100), (616, 100), (65, 75, 95), 1)

    col_esq = [
        "A: Punho fechado + polegar ao lado",
        "B: 4 dedos juntos p/ cima, pol. dobrado",
        "C: Mao curvada em arco de 'C'",
        "D: Indicador p/ cima + pol. no medio",
        "E: 4 dedos curvados em garra",
        "F: 3 dedos p/ cima + pol. POR FORA ind.",
        "G: Indicador p/ cima + pol. colado nele",
        "H: Ind.+Med. p/ cima, pol. meio + inclina",
        "I: Apenas mindinho levantado",
        "J: Mindinho desenhando curva do 'J'",
        "K: Ind.+Med. p/ cima + polegar no meio",
        "L: Polegar e indicador em 90 graus",
        "M: 3 dedos (ind/med/ane) PARA BAIXO",
    ]
    col_dir = [
        "N: 2 dedos (ind/med) PARA BAIXO",
        "O: Pontas unidas ao polegar em 'O'",
        "P: Ind.+Med. na HORIZONTAL + pol. meio",
        "Q: 1 dedo (indicador) PARA BAIXO",
        "R: Indicador e medio CRUZADOS",
        "S: Punho fechado + pol. na frente",
        "T: 3 dedos p/ cima + pol. POR DENTRO",
        "U: Indicador e medio JUNTOS p/ cima",
        "V: Indicador e medio SEPARADOS em 'V'",
        "W: 3 dedos (ind/med/ane) p/ cima",
        "X: Indicador dobrado em GANCHO",
        "Y: Polegar e mindinho (Hang Loose)",
        "Z: Indicador desenhando 'Z' no ar",
    ]

    for idx, txt in enumerate(col_esq):
        cv2.putText(img, txt, (24, 122 + idx * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (230, 235, 245), 1, cv2.LINE_AA)
    for idx, txt in enumerate(col_dir):
        cv2.putText(img, txt, (326, 122 + idx * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (230, 235, 245), 1, cv2.LINE_AA)

    cv2.putText(img, "Comandos: 5 dedos abertos = ESPACO | Polegar+Indicador+Mindinho = APAGAR", (26, 456), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 160), 1, cv2.LINE_AA)


def main():
    print("=" * 65)
    print(" TRADUTOR DE LIBRAS EM TEMPO REAL - OPENCV + CVZONE + PDI (AULA 6)")
    print("=" * 65)

    pdi = ProcessadorPDI()
    classificador = ClassificadorLibras(
        caminho_banco=os.path.join(os.path.dirname(os.path.abspath(__file__)), "sinais_personalizados.json")
    )
    rastreador = RastreadorMao()
    print(f"[INFO] Motor de rastreamento ativo: {rastreador.modo}")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    usar_modo_morfologia_pura = (rastreador.modo == "opencv_puro")

    frase_formada = ""
    sinal_estavel = "---"
    inicio_sinal = time.time()
    TEMPO_CONFIRMACAO = 1.05  # Segundos segurando a mesma letra para digitar
    ultimo_adicionado = ""
    tempo_ultimo_add = 0.0

    modo_treino_ativo = False
    mostrar_ajuda_az = False
    buffer_nome_treino = ""
    ultimos_landmarks: List[Tuple[int, int]] = []
    mensagem_status = "Todas as 26 letras (A-Z) ativas! Aperte [H] para colinha"
    tempo_mensagem = time.time()

    # Caixa fixa para o modo OpenCV Puro (caso o usuário alterne na tecla M)
    roi_fixa = (330, 90, 610, 390)

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            # Caso a webcam esteja desconectada ou ocupada, cria um quadro de aviso amigável
            frame = np.full((480, 640, 3), (35, 35, 45), dtype=np.uint8)
            cv2.putText(frame, "Webcam nao detectada (verifique a camera)", (95, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 180, 255), 2)
            cv2.putText(frame, "Pressione [Q] para sair", (215, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        else:
            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (640, 480))

        sinal_atual = "---"
        confianca = 0.0
        dedos = [0, 0, 0, 0, 0]

        if not usar_modo_morfologia_pura:
            lm_list, bbox = rastreador.detectar(frame)
            if lm_list and bbox:
                ultimos_landmarks = lm_list
                desenhar_mao_cvzone(frame, lm_list, bbox)
                sinal_atual, confianca, dedos = classificador.classificar_por_landmarks(lm_list)
                if classificador.trilha_ativa:
                    desenhar_trilha_movimento(frame, classificador.trilha_ativa, classificador.cor_trilha)

                x1, y1, x2, y2 = bbox
                roi_bgr = frame[y1:y2, x1:x2]
                if roi_bgr.size == 0:
                    roi_bgr = np.zeros((160, 160, 3), dtype=np.uint8)
                mask_aux = criar_mascara_landmarks(roi_bgr.shape, lm_list, bbox)
                _, mascara_hsv = pdi.segmentar_hsv(roi_bgr, mascara_auxiliar=mask_aux)
                resultados_morf = pdi.aplicar_morfologia(mascara_hsv)
            else:
                classificador.limpar_historico()
                # Sem mão na cena: mostra a região central vazia no painel PDI
                x1, y1, x2, y2 = roi_fixa
                cv2.rectangle(frame, (x1, y1), (x2, y2), (100, 100, 120), 1)
                cv2.putText(frame, "Posicione a mao na camera", (x1 + 20, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 200), 1)
                roi_bgr = frame[y1:y2, x1:x2]
                _, mascara_hsv = pdi.segmentar_hsv(roi_bgr)
                resultados_morf = pdi.aplicar_morfologia(mascara_hsv)
        else:
            # Modo 100% OpenCV Puro (HSV + Morfologia Matemática + Convex Hull)
            x1, y1, x2, y2 = roi_fixa
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 230, 255), 2)
            cv2.putText(frame, "Coloque a mao neste quadro (Modo OpenCV Puro)", (x1 - 40, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 255), 1)
            roi_bgr = frame[y1:y2, x1:x2]
            _, mascara_hsv = pdi.segmentar_hsv(roi_bgr)
            resultados_morf = pdi.aplicar_morfologia(mascara_hsv)
            sinal_atual, confianca, qtd_dedos, maior_cont = classificador.classificar_por_morfologia_opencv(resultados_morf["fechamento"])
            dedos = [1 if i < qtd_dedos else 0 for i in range(5)]
            if maior_cont is not None:
                cont_deslocado = maior_cont + np.array([[x1, y1]])
                cv2.drawContours(frame, [cont_deslocado], -1, (0, 255, 128), 2)

        # Lógica da barra de progresso para confirmar letra e adicionar na frase
        # Letras dinâmicas (J e Z) confirmam mais rápido assim que o traço é concluído
        agora = time.time()
        progresso = 0.0
        tempo_alvo = 0.40 if sinal_atual in ("J", "Z") else TEMPO_CONFIRMACAO
        if not modo_treino_ativo and sinal_atual != "---":
            if sinal_atual == sinal_estavel:
                decorrido = agora - inicio_sinal
                progresso = min(1.0, decorrido / tempo_alvo)
                if progresso >= 1.0 and (sinal_atual != ultimo_adicionado or (agora - tempo_ultimo_add) > 1.6):
                    if sinal_atual == "ESPACO":
                        if not frase_formada.endswith(" "):
                            frase_formada += " "
                    elif sinal_atual == "APAGAR":
                        frase_formada = frase_formada[:-1]
                    elif len(sinal_atual) > 1:
                        # Palavra inteira cadastrada (ex: "OLA", "OBRIGADO")
                        frase_formada += (" " if frase_formada and not frase_formada.endswith(" ") else "") + sinal_atual + " "
                    else:
                        frase_formada += sinal_atual

                    ultimo_adicionado = sinal_atual
                    tempo_ultimo_add = agora
                    inicio_sinal = agora
                    if sinal_atual in ("J", "Z"):
                        classificador.limpar_historico()
            else:
                sinal_estavel = sinal_atual
                inicio_sinal = agora
        else:
            sinal_estavel = "---"
            inicio_sinal = agora

        # --- CABEÇALHO ESTILO CVZONE ---
        cv2.rectangle(frame, (0, 0), (640, 62), (24, 26, 32), cv2.FILLED)
        cv2.putText(frame, "TRADUTOR DE LIBRAS - OPENCV & CVZONE", (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        modo_str = "MODO: IA + PDI (21 PONTOS + MORFOLOGIA)" if not usar_modo_morfologia_pura else "MODO: OPENCV PURO (HSV + MORFOLOGIA AULA 6)"
        cv2.putText(frame, modo_str, (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 230, 118), 1, cv2.LINE_AA)

        # Card da Letra/Sinal Atual no canto superior direito do vídeo
        cv2.rectangle(frame, (485, 8), (628, 125), (35, 38, 48), cv2.FILLED)
        cv2.rectangle(frame, (485, 8), (628, 125), (255, 0, 255), 2)
        cv2.putText(frame, "SINAL ATUAL", (503, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 210), 1, cv2.LINE_AA)
        escala_fonte = 1.6 if len(sinal_atual) <= 2 else 0.75
        pos_x_texto = 535 if len(sinal_atual) == 1 else 498
        cv2.putText(frame, sinal_atual, (pos_x_texto, 82), cv2.FONT_HERSHEY_SIMPLEX, escala_fonte, (0, 255, 180), 3, cv2.LINE_AA)

        # Barra de progresso de confirmação da letra
        largura_barra = int(124 * progresso)
        cv2.rectangle(frame, (495, 100), (619, 114), (60, 60, 75), cv2.FILLED)
        if largura_barra > 0:
            cv2.rectangle(frame, (495, 100), (495 + largura_barra, 114), (0, 230, 118), cv2.FILLED)

        # Colinha interativa A-Z na tela (Tecla H)
        if mostrar_ajuda_az and not modo_treino_ativo:
            desenhar_overlay_ajuda_az(frame)

        # Modal de Treino ao Vivo (Tecla T)
        if modo_treino_ativo:
            cv2.rectangle(frame, (60, 175), (580, 295), (20, 20, 30), cv2.FILLED)
            cv2.rectangle(frame, (60, 175), (580, 295), (0, 230, 255), 2)
            cv2.putText(frame, "CADASTRAR NOVO SINAL NA HORA:", (85, 208), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 230, 255), 2)
            cv2.putText(frame, f"Digite a letra/palavra: {buffer_nome_treino}_", (85, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(frame, "Mantenha a mao em posicao e aperte [ENTER] (ou [ESC] p/ cancelar)", (85, 278), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 190, 200), 1)

        # --- BARRA INFERIOR DE TEXTO TRADUZIDO ---
        barra_texto = np.full((60, 640, 3), (18, 20, 26), dtype=np.uint8)
        cv2.line(barra_texto, (0, 0), (640, 0), (255, 0, 255), 2)
        cv2.putText(barra_texto, "TRADUCAO:", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 100, 255), 1, cv2.LINE_AA)
        texto_visivel = frase_formada[-36:] + "|"
        cv2.putText(barra_texto, texto_visivel, (115, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

        if agora - tempo_mensagem < 4.5:
            cv2.putText(barra_texto, mensagem_status, (14, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 230, 255), 1, cv2.LINE_AA)
        else:
            dedos_str = f"Dedos levantados: {dedos} ({sum(dedos)}) | Sinais customizados: {len(classificador.sinais_custom)}"
            cv2.putText(barra_texto, dedos_str, (14, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 170, 185), 1, cv2.LINE_AA)

        coluna_esquerda = np.vstack([frame, barra_texto])  # 540 x 640
        painel_direito = montar_painel_pdi(roi_bgr, mascara_hsv, resultados_morf, largura_painel=340, altura_total=540)
        tela_completa = np.hstack([coluna_esquerda, painel_direito])  # 540 x 980

        cv2.imshow("Tradutor de LIBRAS - OpenCV + CVZone + Morfologia Matematica (Aula 6)", tela_completa)

        key = cv2.waitKey(1) & 0xFF
        if modo_treino_ativo:
            if key == 27:  # ESC cancela treino
                modo_treino_ativo = False
                buffer_nome_treino = ""
            elif key in (13, 10):  # ENTER salva o sinal
                if buffer_nome_treino.strip() and ultimos_landmarks:
                    ok = classificador.cadastrar_sinal(buffer_nome_treino, ultimos_landmarks)
                    if ok:
                        mensagem_status = f"Sinal '{buffer_nome_treino.upper()}' gravado com sucesso!"
                    else:
                        mensagem_status = "Mao nao detectada no momento da gravacao."
                else:
                    mensagem_status = "Posicione a mao na camera e digite o nome do sinal."
                tempo_mensagem = time.time()
                modo_treino_ativo = False
                buffer_nome_treino = ""
            elif key == 8:  # Backspace
                buffer_nome_treino = buffer_nome_treino[:-1]
            elif 32 <= key <= 122 and len(buffer_nome_treino) < 12:
                buffer_nome_treino += chr(key).upper()
            continue

        if key in (ord("q"), ord("Q"), 27):
            break
        elif key in (ord("c"), ord("C")):
            frase_formada = ""
            mensagem_status = "Frase limpa!"
            tempo_mensagem = time.time()
        elif key == 8:  # Backspace
            frase_formada = frase_formada[:-1]
        elif key == 32:  # Espaço
            frase_formada += " "
        elif key in (ord("v"), ord("V")):
            mensagem_status = f"Falando: '{frase_formada.strip()}'"
            tempo_mensagem = time.time()
            falar_texto_assincrono(frase_formada)
        elif key in (ord("m"), ord("M")):
            usar_modo_morfologia_pura = not usar_modo_morfologia_pura
            mensagem_status = "Alternado para Modo OpenCV Puro" if usar_modo_morfologia_pura else "Alternado para Modo IA + PDI"
            tempo_mensagem = time.time()
        elif key in (ord("h"), ord("H")):
            mostrar_ajuda_az = not mostrar_ajuda_az
        elif key in (ord("t"), ord("T")):
            modo_treino_ativo = True
            mostrar_ajuda_az = False
            buffer_nome_treino = ""

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
