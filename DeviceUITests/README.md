# Probe XCUITest do iPad físico

Projeto independente, sem dependência do Isis, BenchmarkApp ou MLX. O runner
controla o app já instalado com `XCUIApplication(bundleIdentifier:)`. Não inclui
exames, pesos, UDID ou equipe de assinatura. Os planos privados fornecem o bundle
ID do viewer e os seletores observados na árvore de acessibilidade.

## Compilar sem instalar ou executar

```sh
python3 DeviceUITests/run.py build
```

Isso executa somente `build-for-testing`, com destino genérico iOS, um job e
assinatura desativada. Para preparar o runner assinado sem instalar:

```sh
python3 DeviceUITests/run.py build --team "$APPLE_DEVELOPMENT_TEAM"
```

O primeiro build local passou com Swift 6 e SDK iPhoneOS. Esse resultado comprova
a compilação; captura de CAMetalLayer, controles do Ajustes e interação no iPad
precisam ser verificados ao executar. Não rode enquanto outro protocolo estiver
usando o aparelho.

## Observar antes de escolher controles

Crie um JSON privado, por exemplo em `.mlx-validation/device-ui/observe.json`:

```json
{
  "viewerBundleID": "<bundle ID observado do Isis lab instalado>",
  "mode": "observe",
  "actions": [
    {"operation": "snapshot", "application": "viewer"},
    {"operation": "snapshot", "application": "settings"},
    {"operation": "snapshot", "application": "springboard"}
  ]
}
```

O viewer precisa estar em execução. Uma ação `launch` explícita pode abri-lo com
`arguments`, se o protocolo exigir, enquanto `activate` preserva o processo já
aberto. No fluxo do lab, `--native-preserve-overlay` mantém a máscara e seleciona
o corte central; use junto dos argumentos de benchmark indicados pelo protocolo
atual, sem `--native-auto-exit`, quando precisar capturar o resultado na tela.

Depois de liberar o aparelho:

```sh
python3 DeviceUITests/run.py run \
  --device "$DEVICE_ID" --team "$APPLE_DEVELOPMENT_TEAM" \
  --plan .mlx-validation/device-ui/observe.json
```

A execução compila/assina somente o pequeno runner. O script imprime apenas a
pasta privada do resultado. Ela contém logs, plano efetivo, `.xcresult` e anexos
exportados. Os anexos `private-screen-*` usam `XCUIScreen.main.screenshot()` para
capturar a composição real da tela, e `private-ax-*` contêm `debugDescription`.
Capturas e AX podem conter informações do exame: não os inclua no patch, GitHub
ou diretórios de evidência pública.

## Operações reais

Cada ação aceita `application`: `viewer`, `settings` ou `springboard`. Os controles
são selecionados por `element.type` e exatamente um `element.identifier` ou
`element.label`, copiados da AX observada. Tipos: `button`, `switch`, `cell`,
`staticText`, `slider`, `scrollView`, `collectionView`, `other`. Um seletor ambíguo
falha, salvo quando `index` informa explicitamente a ocorrência observada.

Operações: `snapshot`, `activate`, `launch`, `home`, `tap`, `doubleTap`,
`swipeUp/Down/Left/Right`, `pinch`, `drag`, `wait`.

- `home` usa o botão Home do dispositivo, permitindo background real.
- `launch` recebe `arguments`, por exemplo os argumentos de lifecycle do lab.
- `pinch` recebe `scale` e `velocity`; age no elemento observado.
- `drag` recebe `from` e `to` como pares de coordenadas normalizadas dentro do
  frame do elemento, entre 0 e 1.
- `wait` espera o elemento observado e, opcionalmente, seu `value` exato, com
  `timeout` em segundos. Não usa pausas fixas para inferir conclusão.
- Cancelar, escolher série e acionar flips usam `tap` nos controles reais
  identificados no snapshot anterior. Não há identificadores de controles do
  Isis ou Ajustes adivinhados no runner.

## Execução offline e restauração

Use `mode: "offline"` e acrescente `network.airplane` e `network.wifi`. Cada um
contém `element` (obrigatoriamente um `switch` observado) e, se necessário,
`navigation`: ações com `application: "settings"` que tornam esse controle
acessível. A navegação precisa funcionar nas páginas produzidas pela inspeção e
pela restauração; confira isso primeiro com `mode: "inspect-network"`.

O script primeiro observa os dois switches sem alterá-los. Salva o estado em
`original-network.json` e no plano efetivo, então inicia a execução offline. O
runner confirma novamente o estado original, ativa modo avião, desativa Wi-Fi e
lê os dois valores. Só executa as ações do viewer se confirmar avião ligado e
Wi-Fi desligado. As ações precisam incluir a espera observável de conclusão da
inferência antes da captura final.

Um `defer` restaura os dois valores originais e confere o resultado mesmo se a
interação do viewer falhar. O wrapper executa uma segunda restauração/verificação
independente quando o anexo inicial confirma que a transação começou no estado
esperado. `report.json` registra os códigos de saída, sem transformar uma falha
em sucesso.

Se o processo/conexão for interrompido antes de preservar os anexos, o relatório
marca a restauração como não verificada. Use o `plan.json` privado salvo, mude
somente `mode` para `restore-network` e execute novamente, ou restaure os valores
observados diretamente no Ajustes. O runner recusa valores de switch que não
sejam `0`/`1` e recusa iniciar a transação se o estado tiver mudado entre as duas
observações.
