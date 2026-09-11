# Reproduzir o Isis com MLX nativo

A cópia de desenvolvimento fica em `../Isis-DICOM-Viewer-TotalSegmentator-Swift`.
O patch desta pasta reproduz suas alterações sobre o commit original
`724873fde543b75143788cc93dab2762e3e88ac9`. Ele inclui a integração anterior de
segmentação Swift e as alterações MLX, de interface e de testes.

## Criar outra cópia local

Requer Python 3.12+, Git e os dois repositórios locais. Execute a partir de
`TotalSegmentator-Swift`:

```sh
python3 tools/isis_integration.py verify --source-original ../Isis-DICOM-Viewer
python3 tools/isis_integration.py create \
  --source-original ../Isis-DICOM-Viewer \
  --destination ../Isis-DICOM-Viewer-MLX-Test
```

O destino precisa ser novo e estar ao lado de `TotalSegmentator-Swift`. A ferramenta
extrai o commit base com `git archive`, executa `git apply --check`, aplica o patch
e confere o SHA-256 de cada arquivo alterado. A cópia é uma árvore de fontes sem
histórico Git; o checkout original e seu staging permanecem intactos. Se houver
falha na criação, somente a nova pasta criada pela ferramenta é removida.

Os caminhos locais em `Packages/Package.swift` continuam apontando para
`../../TotalSegmentator-Swift` e `../../TotalSegmentator-Swift/MLX`. As dependências
vendorizadas `DICOM-Swift` e `MTK` vêm do próprio archive do Isis. Nenhum repositório
é clonado da rede pela ferramenta.

Abra `../Isis-DICOM-Viewer-MLX-Test/Isis DICOM Viewer.xcodeproj`, selecione o target
**Isis DICOM Viewer** e o iPad físico. Assinatura e disponibilidade do dispositivo
continuam dependendo da configuração local do Xcode. A preparação/importação do
bundle Dataset297 está descrita em [MLX_MODEL_CONVERSION.md](../docs/MLX_MODEL_CONVERSION.md);
os resultados e limites da implementação estão em
[MLX_IOS_IMPLEMENTATION.md](../docs/MLX_IOS_IMPLEMENTATION.md).

Aplicar e conferir o patch valida a reprodução das fontes. Isso não executa build,
XCTest ou inferência no aparelho novamente.

## Atualizar o snapshot

Depois de encerrar as edições no fork:

```sh
python3 tools/isis_integration.py export \
  --source-fork ../Isis-DICOM-Viewer-TotalSegmentator-Swift
python3 tools/isis_integration.py verify --source-original ../Isis-DICOM-Viewer
```

O export lê o diff entre o commit base e o working tree, incluindo alterações já
staged. Acrescenta arquivos ainda untracked somente quando são `.swift` dentro de
`Packages/Sources` ou `Packages/Tests`, ou um dos seis notices do MLX com caminho e
SHA-256 fixados na ferramenta em `Docs/Licenses/MLX`. Não executa `git add`, `reset` ou operações
sobre o índice. Antes de substituir o patch/manifesto, reproduz o snapshot num
archive temporário e verifica os arquivos; edições concorrentes que alterem os
bytes durante essa captura fazem a verificação falhar.

Ficam excluídos `.codex`, build/cache, pesos anatômicos e arquivos de exame. A única
exceção são os sete binários minúsculos e sintéticos da integração anterior,
necessários aos seus testes: três DICOM artificiais, um NIfTI artificial e três
pesos de convolução de intensidade. Seus hashes são fixados na ferramenta; uma
alteração impede incluí-los. O exame privado e o bundle Dataset297 não acompanham
o patch.

`isis-native-mlx.json` registra o commit base, HEAD do fork, SHA-256 do patch,
SHA-256 e bit executável de cada arquivo resultante, novos Swift/notices incluídos e caminhos
tracked excluídos. O manifesto não contém caminhos absolutos da máquina.
