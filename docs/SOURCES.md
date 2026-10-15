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
Versões efetivamente instaladas estão em `validation/results.json` e `validation/environment.json`.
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

A topologia foi reimplementada em Swift. `python_tests/reference/plain_unet.py` (removido com o motor
CPU na issue #2751 do Isis-DICOM-Viewer) era uma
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

## Pré-processamento genérico (#2756)

`CompactPreprocessing`, `CompactNormalization` e `CompactResampling` adaptam, sobre os tipos compactos, o
`DefaultPreprocessor.run_case_npy`, o `crop_to_nonzero`, o `ZScoreNormalization`/`CTNormalization`, o
`resample_data_or_seg` e o `convert_predicted_logits_to_segmentation_with_correct_shape` do nnunetv2 2.6.2,
lidos no ambiente fixado em `requirements-mlx-export.txt`. A ordem das somas Float32 do NumPy 2.4.2
(`pairwise_sum` e o agrupamento do buffer de redução) foi medida nesse ambiente. A interpolação segue o
`scipy.ndimage.zoom`/`map_coordinates` do SciPy 1.18.1 e o `resize` do scikit-image 0.26.0. O oráculo é
`tools/mlx_preprocessing_reference.py --plan-cases`.

## Orquestrador de preset (#2757)

`CompactCrop` e `MLXPresetPipeline` adaptam o recorte do TotalSegmentator no commit fixado do catálogo:

- `python_api.py`: o modelo de recorte, com `--robust_crop`, e a máscara da união dos rótulos;
- `nnunet.py`: `crop_to_mask` com cast Int32, máscara vazia, `undo_canonical` e `undo_crop`;
- `cropping.py`: `get_bbox_from_mask` e `crop_to_bbox_nifti`.

O oráculo é `tools/mlx_preset_reference.py`. Ele chama o `nnUNet_predict_image` desse checkout sem passar
pelo `python_api`, que envia estatísticas de uso.

## Partes e estágios (#2759)

`CompactPartCombination` adapta a combinação das partes do `nnunet.py` no commit fixado: a tabela por parte
(`class_map_5_parts`, `class_map_parts_mr`, `class_map_parts_headneck_muscles`, lidas no catálogo) e a
sobrescrita por `np.copyto(..., where=mapped != 0)`. O segundo estágio do `teeth` segue a recursão do
`python_api.totalsegmentator` pelo `crop_model`.

## Pós-processamento (#2760)

`CompactPostprocessing`, `CompactComponents` e `CompactEllipsoid` adaptam o commit fixado:

- `postprocessing.py`: `remove_auxiliary_labels`, `keep_largest_blob_multilabel`,
  `remove_small_blobs_multilabel`, `postprocess_vertebrae_pp`, `dilate_vertebrae_labels`,
  `get_ellipsoid_structuring_element` e `refine_vertebrae_pp_with_body_mask`;
- `nnunet.py`: a ordem das regras e a grade em que o `nnUNet_predict_image` as aplica.

A numeração dos componentes segue o `scipy.ndimage.label` do ambiente fixado, com conectividade 6. A grade do
elemento elipsoidal segue o `np.ogrid` do NumPy fixado, em Float32. O oráculo é
`tools/mlx_postprocessing_reference.py`, que chama essas funções do checkout sobre volumes sintéticos.

## Terminologia por tarefa (#2765)

`tools/generate_task_catalog.py` gera `LabelTerminology.json` a partir de três tabelas vendorizadas sem alteração
em `tools/terminology/`:

- `totalsegmentator_snomed_mapping.csv` do TotalSegmentator (commit `d9eb8d2`);
- o CSV de mesmo nome do SlicerTotalSegmentator (commit `270cac2`, Apache-2.0), que dá os códigos;
- o `SegmentationCategoryTypeModifier-TotalSegmentator.term.json` do mesmo commit, que dá as cores pela regra do
  `getSegmentLabelColor` do Slicer.

A precedência das cores e o desempate por matiz estão em `../Docs/NativeTotalSegmentator.md`.
