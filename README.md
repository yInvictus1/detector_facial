<div align="center">

# 🎯 Detector Facial com CNN

**Detecção de rostos em tempo real usando Redes Neurais Convolucionais e interface Streamlit**

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-DNN-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/Licença-MIT-green?style=for-the-badge)

</div>

---

## 📖 Sobre o Projeto

Aplicação web de **detecção facial** que utiliza uma **Rede Neural Convolucional (CNN)** pré-treinada — especificamente a arquitetura **SSD ResNet-10** do OpenCV — para identificar rostos humanos em imagens estáticas ou via câmera.

A interface, construída com **Streamlit**, permite ajustar parâmetros do modelo em tempo real, visualizar as detecções lado a lado com a imagem original e baixar o resultado anotado.

> **Modelo utilizado:** `res10_300x300_ssd_iter_140000.caffemodel` — detector SSD com backbone ResNet-10, treinado pela equipe do OpenCV com centenas de milhares de imagens.

---

## ✨ Funcionalidades

| Feature                             | Descrição                                                 |
| ----------------------------------- | ----------------------------------------------------------- |
| 📁**Upload de Imagem**        | Suporte a JPG, PNG, BMP e WEBP                              |
| 📷**Câmera ao Vivo**         | Captura de foto pela webcam do dispositivo                  |
| 🎚️**Limiar de Confiança**  | Slider ajustável de 10% a 99%                              |
| 📊**Métricas em Tempo Real** | Nº de rostos, confiança média, tempo de inferência (ms) |
| 🎯**Bounding Boxes**          | Retângulos com % de confiança por rosto detectado         |
| ⬇️**Download do Resultado** | Exporta imagem PNG com as detecções marcadas              |
| 📖**Aba Explicativa**         | Pipeline CNN completo e detalhes do modelo                  |

---

## 🧠 Arquitetura CNN

```
Imagem de Entrada
      │
      ▼
Redimensionar para 300×300 px
      │
      ▼
Criar Blob (normalização + subtração de média ImageNet)
  Média: [104.0, 177.0, 123.0]
      │
      ▼
Forward Pass — SSD + ResNet-10 (Caffe / OpenCV DNN)
      │
      ▼
Filtrar detecções pelo limiar de confiança
      │
      ▼
Mapear bounding boxes para resolução original
      │
      ▼
Imagem Anotada + Métricas
```

| Parâmetro             | Valor                       |
| ---------------------- | --------------------------- |
| Arquitetura            | SSD + ResNet-10             |
| Framework              | Caffe via OpenCV DNN        |
| Resolução de entrada | 300 × 300 px               |
| Saída                 | Bounding boxes normalizados |
| Precisão numérica    | FP32                        |
| Tamanho do modelo      | ~1.8 MB                     |

---

## 🚀 Instalação e Uso

### Pré-requisitos

- Python 3.8 ou superior
- pip

### 1. Clone o repositório

```bash
git clone https://github.com/yInvictus1/detector_facial.git
cd detector_facial
```

### 2. Instale as dependências

```bash
pip install -r requirements.txt
```

### 3. Baixe os pesos da CNN

```bash
python download_models.py
```

> Os arquivos `deploy.prototxt` e `res10_300x300_ssd_iter_140000.caffemodel` serão salvos na pasta `models/`. O download é feito diretamente do repositório oficial do OpenCV.

### 4. Inicie a aplicação

```bash
streamlit run app.py
```

Acesse no navegador: **http://localhost:8501**

---

## 📁 Estrutura do Projeto

```
detector_facial/
│
├── app.py                  # Aplicação Streamlit principal
├── download_models.py      # Script de download dos pesos CNN
├── requirements.txt        # Dependências Python
├── README.md               # Este arquivo
│
└── models/                 # Criado automaticamente pelo download
    ├── deploy.prototxt                         # Arquitetura da rede (Caffe)
    └── res10_300x300_ssd_iter_140000.caffemodel  # Pesos treinados (~1.8 MB)
```

---

## ⚙️ Parâmetros do Modelo

### Limiar de Confiança

O limiar controla o equilíbrio entre **sensibilidade** e **precisão**:

| Limiar                | Comportamento                                                                  |
| --------------------- | ------------------------------------------------------------------------------ |
| `< 30%`             | Detecta mais rostos, mas pode gerar falsos positivos                           |
| `50%` *(padrão)* | Equilíbrio recomendado para uso geral                                         |
| `> 80%`             | Apenas detecções de alta certeza — pode perder rostos distantes ou parciais |

---

## 📦 Dependências

```txt
streamlit>=1.32.0
opencv-python-headless>=4.9.0
numpy>=1.26.0
Pillow>=10.2.0
requests>=2.31.0
```

> **Nota:** Utiliza `opencv-python-headless` (sem dependências de GUI) para compatibilidade com servidores e ambientes de cloud.

---

## 🌐 Deploy (opcional)

### Streamlit Community Cloud

1. Faça fork deste repositório
2. Acesse [share.streamlit.io](https://share.streamlit.io)
3. Conecte seu repositório GitHub
4. Defina `app.py` como arquivo principal
5. Clique em **Deploy**

> O download dos modelos ocorre automaticamente na primeira execução via botão na interface.

---

## 🔮 Possíveis Melhorias

- [ ] Suporte a vídeos (MP4, AVI)
- [ ] Processamento de stream de webcam em tempo real com `streamlit-webrtc`
- [ ] Estimativa de pose e landmarks faciais (68 pontos)
- [ ] Reconhecimento facial (identificação de pessoas)
- [ ] Exportar relatório em PDF com todas as detecções
- [ ] Suporte a GPU via CUDA no OpenCV DNN

---

## 📄 Licença

Distribuído sob a licença **MIT**. Veja o arquivo `LICENSE` para mais detalhes.

---

## 🙏 Créditos

- **Modelo CNN**: [OpenCV — Face Detector DNN](https://github.com/opencv/opencv/tree/master/samples/dnn/face_detector)
- **Interface**: [Streamlit](https://streamlit.io)
- **Visão Computacional**: [OpenCV](https://opencv.org)

---

<div align="center">
  Feito com ❤️ usando Python · OpenCV · Streamlit
</div>
