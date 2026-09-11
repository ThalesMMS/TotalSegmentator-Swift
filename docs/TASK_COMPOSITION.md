# Registro de modelos, composição e dependências — 0.3

O registro é offline e explícito. Não é uma implementação completa do registro de tarefas 2.18.0,
não escolhe modelos pelo nome de uma pasta e não transfere pesos pela rede.

## Compor modelos já exportados

Exemplo estrutural de `composition.json` (os nomes dos labels precisam existir nos bundles indicados):

```json
{
  "format": "ts-swift-composition-v1",
  "task": "my_task",
  "profile": "standard",
  "labels": {"5": "organ_a", "7": "organ_b"},
  "parts": [
    {"name": "organs", "source": "exports/part_a"},
    {"name": "bones", "source": "exports/part_b"}
  ],
  "dependencies": [
    {"name": "locator", "source": "exports/coarse", "use": "crop", "labels": [1], "margin_mm": [20, 20, 20]}
  ]
}
```

```bash
python tools/compose_task_bundle.py --spec composition.json \
  --output native_models/my_task --native .build/debug/ts-swift
python tools/build_model_registry.py --root native_models my_task
```

Os caminhos `source` são relativos ao arquivo de composição, ou absolutos. Os caminhos dentro de cada bundle
precisam ser relativos, sem traversal ou symlinks externos. A composição copia apenas arquivos declarados
por manifestos e mantém hashes. Não altera os bundles de origem nem publica um resultado quando ocorre erro.
Partes precisam concordar sobre orientação canônica e reamostragem externa. Dependências ocultas numa parte
são recusadas: declare-as na composição. As dependências podem conter seus próprios bundles encadeados verificados.

O mapa global não renomeia anatomia: cada nome precisa coincidir com o original. Seu ID pode ser remapeado;
background continua 0. Folds da mesma parte são combinados em logits. Partes diferentes seguem a ordem declarada:
o foreground posterior substitui conflitos do anterior, como no pipeline de combinação de partes implementado.
Tarefas/artefatos restritos conservam a restrição mesmo quando a composição recebe outro nome; execução é recusada.

A ferramenta usa `validate_bundle` no Swift antes de publicar. Essa operação verifica o manifesto e as referências
com hashes; não executa a rede, não atesta equivalência clínica e não concede licença. `segment` aplica a política
de licença em separado e continua recusando os modelos restritos.

## Registro

`native_models/registry.json` segue este formato:

```json
{
  "format": "ts-swift-registry-v1",
  "entries": [
    {"task": "my_task", "profile": "standard", "path": "my_task", "manifest_sha256": "HASH_SHA256_REAL_DO_TASK_JSON"}
  ]
}
```

Use a ferramenta para calcular o hash real, não o placeholder. Cada par tarefa/perfil é único.
Bundles são filhos do diretório de registro e precisam possuir hashes dos grafos/pesos.
O runtime recusa modelo ausente, hash divergente, perfil incorreto, caminho externo e índice ambíguo.
Nenhum arquivo existente de registro é sobrescrito; atualizações transacionais do registro ainda não foram implementadas.

```bash
.build/debug/ts-swift segment -i exam.nii.gz -o segmentation.nii.gz \
  --model-root native_models --task my_task --ml
```

Na API Python, use `native_model_root=...` ou `TS_SWIFT_MODEL_ROOT`. Para um bundle individual,
use `native_model_directory=...` ou `TS_SWIFT_MODEL_DIR`. As duas seleções explícitas não podem ser combinadas.

## Dependências no manifesto nativo

Cada entrada de `dependencies` contém `name`, `bundle`, `manifest_sha256`, `labels` e `use`.
`bundle` aponta para um filho contido no bundle pai. São verificados o hash do manifesto filho,
os hashes de seus modelos, a existência dos labels e a ausência de ciclos; a profundidade máxima é 16.
A validação precede os kernels, inclusive para dependências cujos resultados não serão necessários ao ROI subset.

- `use: "crop"`: executa o modelo preliminar e recorta o volume de entrada no espaço original; permite
  `margin_mm` nas três direções de índice do volume. Apenas uma dependência crop é aceita. Foreground ausente
  produz um resultado NIfTI vazio explícito, sem executar o modelo principal.
- `use: "mask"`: intersecta a saída final com os labels da dependência no grid original. `dilation` está em
  iterações/voxels, não milímetros. Zero significa sem expansão.
- `use: "cascade"`: fornece uma segmentação anterior para formar canais adicionais de entrada.

Em `models[].cascade_inputs`, declare a dependência, os labels na ordem dos canais e o resampling categórico:

```json
{
  "dependency": "previous_stage",
  "labels": [1, 2],
  "resampling": {"order": 0, "order_z": 0, "separate_z": "auto", "anisotropy_threshold": 3.0}
}
```

A máscara anterior acompanha crop/orientação/resampling externos e a preparação do modelo.
Os labels discretos são reamostrados e depois convertidos em one-hot. Os canais resultantes são anexados
após a normalização dos canais de imagem. A rede exportada precisa ter sido treinada para receber exatamente
esses canais. O compositor não modifica, treina ou redimensiona seus pesos.

O exportador automático de planos ainda recusa `previous_stage`; use a composição apenas quando os planos,
a ordem dos canais e os bundles foram preparados/verificados explicitamente. A existência do mecanismo de
cascata não demonstra paridade com todas as tarefas nnU-Net/TotalSegmentator.
