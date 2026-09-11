# Evidências

O resultado vigente é a etapa **0.4**, em `round4/`.

- `round4/clean-build.log`: build debug em diretório inicialmente vazio.
- `round4/clean-tests.xml` e `.log`: **865** casos, zero falhas/erros/skips, executável da build limpa.
- `round4/full-tests.xml` e `.log`: mesma seleção na build de trabalho, **865** aprovados.
- `round4/upstream-integrity.log`: quatro arquivos originais idênticos aos blobs; 14 casos executados.
- `round4/checkpoint-demo.json`: checkpoint sintético treinado → conversão → CLI Swift, comparação numérica.
- `round4/checkpoint-demo-native-cli.log`: saída/proveniência da inferência com PATH sem Python.
- `round4/results.json`: contagens e limites; 182 casos novos próprios, nenhum original novo.
- `round4/environment.json`: versões efetivamente instaladas e pacotes ausentes.
- `round4/capabilities.json`: capacidades declaradas pelo executável compilado.
- `round4/baseline-0.3.log`: baseline de 683 casos antes das modificações.
- `round4/development-*`: falhas intermediárias que foram corrigidas; não são o aceite final.
- `upstream-blobs.json`: hashes Git dos arquivos originais inalterados.

`round3/`, `round2/` e `previous/` são evidências históricas. Não somar repetições de execução.
Nem a contagem 865 nem os checkpoints sintéticos demonstram aprovação da suíte original completa
ou dos pesos anatômicos TotalSegmentator. Não houve nnUNetPredictor oficial, macOS, GPU ou hosts.
A execução interrompida por timeout do processo de ferramenta foi repetida até a conclusão registrada;
os relatórios full/clean correspondem apenas às execuções completas.
