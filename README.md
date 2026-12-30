# IA en Producción · Retos y Skills (por potenzIA)

Repositorio práctico del hub **IA en Producción** ([iaenproduccion.web.app](https://iaenproduccion.web.app)).

Aquí vive únicamente el material que necesitas para practicar en tu máquina y auditar tus proyectos con agentes de código.

- `retos/<area>/` contiene soluciones de referencia ejecutables en local, sin uso de nube, con `README.md`, dependencias pinneadas y pruebas automáticas con `pytest`.
- `skills/<area>/SKILL.md` contiene archivos de auditoría verificable para darle a tu agente de código después de resolver cada reto por tu cuenta.

## Las 7 áreas disponibles (38 temas, 7 retos y 7 skills)

| Área | Reto práctico | Skill para tu agente |
|---|---|---|
| Infraestructura General | [`retos/infraestructura-general/`](retos/infraestructura-general/) | [`skills/infraestructura-general/SKILL.md`](skills/infraestructura-general/SKILL.md) |
| Cómo funcionan los LLMs | [`retos/como-funcionan-los-llms/`](retos/como-funcionan-los-llms/) | [`skills/como-funcionan-los-llms/SKILL.md`](skills/como-funcionan-los-llms/SKILL.md) |
| Apps y Agentes con LLMs | [`retos/ingenieria-ia-aplicada/`](retos/ingenieria-ia-aplicada/) | [`skills/ingenieria-ia-aplicada/SKILL.md`](skills/ingenieria-ia-aplicada/SKILL.md) |
| Datos y Analítica | [`retos/data-science-aplicado/`](retos/data-science-aplicado/) | [`skills/data-science-aplicado/SKILL.md`](skills/data-science-aplicado/SKILL.md) |
| Machine Learning Básico | [`retos/ml-basico/`](retos/ml-basico/) | [`skills/ml-basico/SKILL.md`](skills/ml-basico/SKILL.md) |
| Serving y Escala de Modelos | [`retos/infraestructura-ia-basica/`](retos/infraestructura-ia-basica/) | [`skills/infraestructura-ia-basica/SKILL.md`](skills/infraestructura-ia-basica/SKILL.md) |
| Producto de IA | [`retos/producto-para-fde/`](retos/producto-para-fde/) | [`skills/producto-para-fde/SKILL.md`](skills/producto-para-fde/SKILL.md) |

Todos los retos se validan en cada push mediante GitHub Actions (`.github/workflows/ci.yml`), incluyendo escaneo de secrets con Gitleaks.

## Cómo empezar rápido

```bash
git clone https://github.com/ykro/ia-en-produccion.git
cd ia-en-produccion/retos/infraestructura-general
cp -n .env.example .env
docker compose up --build -d --wait
```

Cada carpeta `retos/<area>/` trae su propio `README.md` con los comandos exactos para levantar el entorno y correr `pytest -v`.

## Cómo usar un `SKILL.md` con tu agente

Copia el archivo del área dentro del directorio de skills de tu agente conservando el nombre de la carpeta para que coincida con el campo `name`.

```bash
# Ejemplo para .agents/skills (también aplica a .claude/skills o .cursor/skills)
mkdir -p .agents/skills/infraestructura-general
cp skills/infraestructura-general/SKILL.md .agents/skills/infraestructura-general/SKILL.md
```
