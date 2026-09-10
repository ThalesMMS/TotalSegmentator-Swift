# Fontes e escopo de referência

## Repositório solicitado

`ThalesMMS/TotalSegmentator-OsiriX-Horos-Plugin-dev`, snapshot
`b9e0de67059799e93e63a9f09bbfd99a300312d9`.

Interfaces e comportamentos conferidos no conector GitHub: `totalsegmentator/nnunet.py`,
`totalsegmentator/python_api.py`, `totalsegmentator/nifti_ext_header.py`, além do conteúdo
da entrega anterior. Os arquivos de teste originais incluídos são identificados por Git blob
em `validation/upstream-blobs.json` e verificados por script. Não foi feito um novo checkout
completo, nem alterado o repositório remoto.

A distinção entre backend de referência da raiz e distribuição instalada 2.18.0 é registrada
pelo próprio projeto em `BACKEND_UPGRADE_2_18_0.md` no snapshot acima. Este pacote não atualiza
os manifests, ambiente Python gerenciado, recursos ou executáveis do plugin.

## nnU-Net e auxiliares consultados

Fontes primárias consultadas para preparação, layout do reader, exportação e restauração de logits:

- https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/preprocessing/preprocessors/default_preprocessor.py
- https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/preprocessing/resampling/default_resampling.py
- https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/preprocessing/normalization/default_normalization_schemes.py
- https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/imageio/nibabel_reader_writer.py
- https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/inference/predict_from_raw_data.py
- https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/inference/export_prediction.py
- https://github.com/MIC-DKFZ/batchgenerators/blob/master/batchgenerators/augmentations/utils.py

Esses endereços em master são fontes de consulta, não locks de dependência. A implementação
exporta um contrato próprio versionado e recusa variantes não suportadas. Os planos/dataset
originais devem acompanhar cada bundle real; a versão de treinamento não deve ser presumida.
O ambiente completo nnunetv2 não estava instalado aqui. Os testes de conversão usaram PyTorch
real e uma interface de predictor simulada, sem executar o carregador oficial de checkpoints.

## DICOM

Definições normativas usadas para o subconjunto do reader:

- Image Plane Module / posição, orientação e PixelSpacing:
  https://dicom.nema.org/medical/dicom/2023d/output/chtml/part03/sect_C.7.6.2.html
- Native Pixel Data / BitsAllocated, BitsStored, HighBit e representação signed:
  https://dicom.nema.org/medical/dicom/current/output/chtml/part05/chapter_8.html
- Little Endian byte ordering:
  https://dicom.nema.org/medical/dicom/2019e/output/chtml/part05/sect_7.3.html

A leitura dessas seções não equivale à implementação ou certificação de todo o padrão DICOM.
Os limites e rejeições do subconjunto implementado estão em README. Os fixtures foram montados
em Python com `struct`, sem pydicom; interoperabilidade com implementações de scanners não foi executada.

## Oráculos numéricos usados nos testes

PyTorch para redes, SciPy e scikit-image para interpolação/morfologia, NumPy para arrays,
`struct`/`gzip` para NIfTI e DICOM binários independentes, e `hashlib` para SHA-256.
Versões efetivamente instaladas estão em `validation/results.json` e `validation/environment.txt`.
Bibliotecas Python só são dependências de conversão/teste/interop, não do processo Swift de inferência.
