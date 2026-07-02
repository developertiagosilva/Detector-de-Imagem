import os
import shutil

from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
from django.conf import settings

from ultralytics import YOLO

# Carrega modelo YOLO
model = YOLO("yolo11n.pt")


def home(request):

    contexto = {}

    if request.method == 'POST' and request.FILES.get('imagem'):

        imagem = request.FILES['imagem']

        # Salva imagem original
        fs = FileSystemStorage()

        nome_arquivo = fs.save(imagem.name, imagem)

        caminho_imagem = fs.path(nome_arquivo)

        # Detecta objetos e salva imagem
        results = model(
            caminho_imagem,
            save=True
        )

        # Caminho REAL salvo pelo YOLO
        # imagem_detectada = results[0].save_dir / imagem.name
        imagem_detectada = os.path.join(
            results[0].save_dir,
            os.path.basename(caminho_imagem)
        )

        # Pasta final no MEDIA
        pasta_resultados = os.path.join(
            settings.MEDIA_ROOT,
            "resultados"
        )

        os.makedirs(pasta_resultados, exist_ok=True)

        # Caminho final
        caminho_final = os.path.join(
            pasta_resultados,
            imagem.name
        )

        # Copia imagem anotada
        shutil.copy(
            str(imagem_detectada),
            caminho_final
        )

        # Objetos detectados
        objetos = []

        for box in results[0].boxes:

            classe_id = int(box.cls[0])

            confianca = float(box.conf[0])

            nome_classe = model.names[classe_id]

            objetos.append({
                'nome': nome_classe,
                'confianca': round(confianca * 100, 1)
            })

        contexto = {

            'imagem_resultado': f'/media/resultados/{imagem.name}',

            'objetos': objetos,
        }

    return render(
        request,
        'detector/index.html',
        contexto
    )