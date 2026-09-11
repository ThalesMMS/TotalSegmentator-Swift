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
Até a etapa 0.3, os testes do exportador usaram PyTorch real e uma interface de predictor
simulada. Na etapa 0.4 foi acrescentada uma rota direta com checkpoints sintéticos e construção
do grafo em Swift, descrita abaixo. O carregador/predictor oficial não foi executado.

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

## Continuação 0.4 — conversão direta e arquitetura

Revisão adicional nesta etapa (10/09/2026), com identidades de blobs retornadas pelo
conector GitHub. As fontes do nnU-Net consultadas em `master` não são locks de instalação;
os hashes abaixo identificam o conteúdo observado. O pacote **não instala nem inclui**
esta árvore upstream como dependência de inferência.

| Repositório / caminho | Referência / Git blob SHA-1 |
|---|---|
| MIC-DKFZ/dynamic-network-architectures | v0.4.2, commit `6775ca5c59c1ec737a7f7b070202f6e6af272316` |
| `architectures/unet.py` | `6145357217eb77c710894dd7b18c622f0d4fcf80` |
| `building_blocks/simple_conv_blocks.py` | `295fdd6866956d5dabed9c2366100b357d11eb2b` |
| `building_blocks/plain_conv_encoder.py` | `ec5329e429361a116a1d93e09c1bb34f2575749b` |
| `building_blocks/unet_decoder.py` | `874d93f1645cb6c12482969aaa3d4438a4b721e0` |
| `building_blocks/residual.py` | `180fe6441ff1c95e2305b2b378439f0529b8c028` |
| `building_blocks/residual_encoders.py` | `db56fd40904a80c6ff798b6f0ddd6d1048e96d24` |
| MIC-DKFZ/nnUNet `nnunetv2/preprocessing/resampling/resample_torch.py` | `fd0838e96b56053f6fce02756780551b943fc4e0` |
| `nnunetv2/utilities/plans_handling/plans_handler.py` | `eab65885aef44688904707caea4094394758ba33` |
| `nnunetv2/inference/predict_from_raw_data.py` | `9b5b92a188fa571ada706fc02c0816e7ddbf6710` |
| `nnunetv2/training/nnUNetTrainer/variants/training_length/nnUNetTrainer_Xepochs_NoMirroring.py` | `5f32bd77216a1b0c3249f2906a91dd28945486f0` |
| `nnunetv2/training/nnUNetTrainer/variants/data_augmentation/nnUNetTrainerNoMirroring.py` | `f351e406306e9d6a7d0ca441c27b1c708e25f398` |
| pytorch/pytorch v2.10.0 `aten/src/ATen/native/cpu/UpSampleKernel.cpp` | `79583b59edaf1b0761317445588e5be0948e2ef3` |
| Repositório solicitado `totalsegmentator/python_api.py`, base b9e0de6 | `0c36d0e1ee7e660ab79111fa73adb6b1d964cdd4` |
| Repositório solicitado `totalsegmentator/custom_trainers.py`, base b9e0de6 | `d50fed33986b7a9265bba9c75e4366d9a8bef4c2` |

A topologia foi reimplementada em Swift. `python_tests/reference/plain_unet.py` é uma
**adaptação reduzida para oracle de testes** da arquitetura consultada, não uma cópia integral
nem a biblioteca DNA instalada. Ela utiliza operadores reais PyTorch e conserva o layout de
nomes/aliases de camadas necessário para testar importação. Nenhum desses módulos Python é
importado pela inferência Swift. As redes de teste são pequenas e têm pesos sintéticos.

O método de coordenadas half-pixel também foi comparado ao header `ATen/native/UpSample.h`
da instalação PyTorch 2.10.0 presente no ambiente. Foram usados os resultados efetivos de
`torch.nn.functional.interpolate` como oracle, incluindo casos no limiar de rótulos 0,5.

As receitas `HistoricalTasks.swift` são limitadas a total/total_mr e três perfis, baseadas no
`python_api.py` histórico acima, nos mapas de classes e no step fraction observado em
`totalsegmentator/nnunet.py` (`043159d8b4bd5e4fbba3e6315a48f75482782141`). Não representam o
registro da distribuição instalada 2.18.0. A adequação de um peso local exige teste com o
pipeline de origem, mesmo quando seus metadados e nomes coincidem.
