# 🤟 Tradutor de LIBRAS em Tempo Real — Visão Computacional & PDI (Python + OpenCV)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=for-the-badge&logo=google&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)

Aplicação de **Visão Computacional em Tempo Real** em **Python** capaz de traduzir via webcam o **Alfabeto Datilológico completo de LIBRAS (todas as 26 letras, A–Z)** para texto e síntese de voz, combinando técnicas clássicas de **Processamento Digital de Imagens (Morfologia Matemática)** com rastreamento de **21 landmarks anatômicos da mão (MediaPipe / CVZone)** e aprendizado instantâneo (**KNN**).

---

## ✨ Principais Funcionalidades

- **🔤 Reconhecimento Completo do Alfabeto A–Z em Tempo Real:**
  - Letras estáticas, letras orientadas para baixo (`M`, `N`, `Q`), orientadas horizontalmente (`P`) e distinção oficial entre `F` e `T`.
  - **Rastreamento de Trajetória para Letras Dinâmicas (`H`, `J`, `K`, `Z`):** detector de movimento temporal com rastro luminoso em tempo real na tela.
- **🔬 Pipeline de Processamento Digital de Imagens (PDI) & Morfologia Matemática (`pdi_morfologia.py`):**
  - Conversão `BGR → HSV` (`cv2.cvtColor`) e segmentação por faixa (`cv2.inRange`).
  - Operações morfológicas: **Abertura**, **Fechamento**, **Contorno Morfológico** e **Esqueletização Iterativa** com elementos estruturantes configuráveis (Elipse, Cruz e Retângulo).
  - **Modo Híbrido vs. Modo OpenCV Puro** alternáveis ao vivo (`cv2.findContours`, `cv2.convexHull` e `cv2.convexityDefects`).
- **🧠 Treinamento Instantâneo de Novos Sinais (KNN ao Vivo):**
  - Permite gravar e treinar novos gestos/palavras direto pela webcam (persistidos em JSON) sem precisar reiniciar o programa.
- **🔊 Síntese de Voz Integrada (`pyttsx3`):**
  - Leitura em voz alta da frase traduzida diretamente nas caixas de som.

---

## 🏗️ Arquitetura do Pipeline

```mermaid
flowchart LR
    CAM["📷 Webcam (OpenCV)"] --> PDI["🔬 Pipeline PDI (HSV + Morfologia Matemática)"]
    CAM --> MP["🖐️ MediaPipe Hand Landmarker (21 Pontos)"]
    PDI --> MODE{"Modo de Execução"}
    MP --> MODE
    MODE -->|"Híbrido (IA + PDI)"| GEO["📐 Classificador Geométrico A-Z + Rastro (H,J,K,Z)"]
    MODE -->|"OpenCV Puro"| HULL["🔺 Contornos + Convex Hull / Defeitos"]
    GEO --> KNN["🧠 KNN Customizável (Sinais Gravados)"]
    KNN --> UI["🖥️ Interface HUD + Colinha A-Z + Síntese de Voz"]
    HULL --> UI
```

---

## 📂 Estrutura do Projeto

```text
Tradutor-LIBRAS-OpenCV/
├── tradutor_libras.py        # Aplicação principal, interface HUD, painel de PDI ao vivo e síntese de voz
├── classificador_libras.py   # Classificador geométrico A–Z, detector de trajetória (H,J,K,Z), KNN e OpenCV Puro
├── pdi_morfologia.py         # Segmentação HSV e operadores de Morfologia Matemática (Abertura, Fechamento, Esqueleto)
├── hand_landmarker.task      # Modelo MediaPipe local para detecção offline dos 21 pontos da mão
├── requirements.txt          # Dependências Python
└── instalar_e_executar.bat   # Script de setup e execução automática no Windows
```

---

## 🚀 Como Executar Localmente

### Pré-requisitos
- **Python 3.10, 3.11 ou 3.12**
- **Webcam** conectada

### Execução Rápida (Windows)
Dê dois cliques em `instalar_e_executar.bat` — o script cria o ambiente virtual `.venv`, instala as dependências e inicia o tradutor automaticamente.

### Execução Manual (Windows / Linux / macOS)

```bash
git clone https://github.com/DaviMirandaVaz/Tradutor-LIBRAS-OpenCV.git
cd Tradutor-LIBRAS-OpenCV

python -m venv .venv
# Windows: .\.venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
python tradutor_libras.py
```

### ⌨️ Atalhos na Interface

| Tecla | Ação |
| :--- | :--- |
| **`H`** | Exibe / oculta a colinha visual do Alfabeto A–Z na tela |
| **`T`** | Treina / grava um novo sinal customizado via KNN ao vivo |
| **`V`** | Sintetiza em voz alta a frase traduzida |
| **`M`** | Alterna entre Modo Híbrido (IA + PDI) e Modo OpenCV Puro |
| **`C`** | Limpa a frase atual |
| **`Espaço` / `Backspace`** | Adiciona espaço ou apaga a última letra |
| **`Q` ou `ESC`** | Encerra a aplicação |

---

## 👨‍💻 Autor

Desenvolvido por **Davi Miranda Vaz**  
🎓 Ciência da Computação — IFSULDEMINAS (Campus Passos)  
🔗 [LinkedIn](https://www.linkedin.com/in/davimirandavaz/) • [GitHub](https://github.com/DaviMirandaVaz)
