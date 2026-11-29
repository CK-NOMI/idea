# Published GPU log redactions

Each evaluation engine log has one internal TCP address and port replaced with `tcp://<internal-endpoint>`. All other bytes are identical. The original engine logs are retained locally.

| Log | Original SHA-256 | Published SHA-256 |
|---|---|---|
| eval-brief.log | `c00c54e5a6050f0e8f2f52aa703c6b5a3db98110b1cfeeac9fa388e2e3d93e9e` | `dc32f7f5c317bc9613f000219f7607452d1c1dbd5399691fcb233b49ddc2f0fe` |
| eval-bytecode.log | `69a6938553235561e1fc6f1fcfe65d3756eaf9fe4c1931018fe5037ab5d0e481` | `08ee4d1e1ce22fe42cb2d2d370c5a1851d8d4d4111aaa0effc31de0d68cdd7d2` |
| eval-expression.log | `a440a7f88b456d2c1f2caca39142291d797b7264b590969d7719ccbaaa3dc015` | `5f4ba92eec685d304f2be6876bde1757593989443614e4f6c0382c076861252c` |
