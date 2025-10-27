import pandas as pd
from sqlalchemy import create_engine, text

# Configura tu conexión MySQL
user = 'eficazes_sergio_amador'
password = 'UpF6UmQ(vBicSmb5'
host = 'curaescolar.com.mx'
port = 3306
main_db = 'eficazes_pro-api'

engine = create_engine(f"mysql+pymysql://{user}:{password}@{host}:{port}/")

# Obtener todas las bases que empiecen con "eficazes_snaphot"
with engine.connect() as conn:
    result = conn.execute(text("SHOW DATABASES"))
    all_databases = [row[0] for row in result]
    snapshots = [db for db in all_databases if db.startswith("eficazes_snaphot")]

print(f"Se encontraron {len(snapshots)} snapshots:")
for snap in snapshots:
    print(f" - {snap}")

query_template = """
SELECT 
    a.id_alumno,
    a.anios_bachillerato,
    a.anios_prescolares,
    a.anios_primaria,
    a.anios_secundaria,
    a.en_grado_incorrecto,
    a.en_repeticion,
    a.es_becado,
    a.total_parentescos,
    pa.parentesco,
    mh.id_materia_h,
    mh.nombre_materia,
    mh.promedio_materia,
    mh.promedio_ponderado,
    ev.calificacion,
    ev.periodo,
    r.descripcion,
    c.ciclo,
    e.nivel AS nivel_escuela,
    '{snapshot}' AS snapshot_origen
FROM {snapshot}.alumnos a
LEFT JOIN {snapshot}.escuelas e ON e.id_escuela = a.id_escuela
LEFT JOIN {snapshot}.padres_alumnos pa ON pa.id_alumno = a.id_alumno
LEFT JOIN `{main_db}`.materias_historicas mh ON mh.id_alumno = a.id_alumno
LEFT JOIN `{main_db}`.evaluaciones ev ON ev.id_materia_h = mh.id_materia_h
LEFT JOIN `{main_db}`.ciclos c ON c.id_ciclo = mh.id_ciclo
LEFT JOIN `{main_db}`.rastros r ON r.id_alumno = a.id_alumno
WHERE mh.id_materia_h IS NOT NULL
"""

# Ejecutar la consulta en cada snapshot
df_list = []

for snapshot in snapshots:
    print(f"\n▶️ Consultando snapshot: {snapshot}")
    query = query_template.format(snapshot=snapshot, main_db=main_db)
    try:
        df = pd.read_sql(query, engine)
        df_list.append(df)
    except Exception as e:
        print(f"⚠️ Error al consultar {snapshot}: {e}")

# Unificar todo y exportar
if df_list:
    df_final = pd.concat(df_list, ignore_index=True)
    df_final.to_csv("dataset_desercion_final.csv", index=False, encoding="utf-8-sig")
    print("\n✅ Exportación completada: dataset_desz cx1ercion_final.csv")
else:
    print("\n❌ No se pudieron extraer datos de ningún snapshot.")