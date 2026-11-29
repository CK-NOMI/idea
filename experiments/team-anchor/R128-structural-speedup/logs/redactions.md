# Published GPU log redactions

Each engine log has one internal TCP address and port replaced with `tcp://<internal-endpoint>`. All other bytes are identical. The original engine logs are retained locally.

| Log | Original SHA-256 | Published SHA-256 |
|---|---|---|
| short-ar.log | `e52f222c1f9b26ada03fd334fc953f0f5533d75a5038f763b852d97d16054e21` | `63e655250986c1f1f038df4100f72be903045aebdb8e72075fc366db1afb7bab` |
| short-mtp1.log | `421fa2dfcabd7850f7aeb00da0d3e91af448d12305ca01d6017fdf59aa01372d` | `6dbb327580033b973b764cc617febde88a6ad07cd7d17ebb717a8c44ba293230` |
