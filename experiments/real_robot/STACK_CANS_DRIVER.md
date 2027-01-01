# Совместимость Stack Cans с драйвером MIPT

Проверены локальные копии `mipt-main`, `mipt-pyagxarm-test` и `pi05-inference`. Они находятся в `C:\Users\Andrei\Desktop\tmp_rob`. В текущем окружении нет ROS и доступа к ПК робота. Версию работающего контейнера, наблюдения и аппаратный останов нужно подтвердить на стенде.

## Что подтверждено по исходникам

| Узел | Контракт V2 и сверка |
| --- | --- |
| Команды правой руки | `mipt-main/services/drivers/arms/piper_sdk_node.py` принимает `sensor_msgs/msg/JointState` на `/fr/joint_ctrl_single`. Узел `/fr/piper` также публикует статус. Команда содержит шесть углов в рад и ширину в м. Седьмое значение `velocity` задаёт процент скорости, а седьмое `effort` усилие захвата. Для приёма команды нужны включённые приводы, корректные поля и возраст команды `0 ≤ age < 150 мс`. Публикация команды не даёт подтверждения её исполнения. |
| Вариант с сервисом | `mipt-pyagxarm-test/services/drivers/arms/piper_sdk_node.py` использует `/fr/driver_command` типа `motion_interfaces/srv/DriverCommand`. Для V2 нужен вариант графа `joint_state_topic`. При обнаружении варианта с сервисом или неоднозначного графа `probe-driver` возвращает код 2. |
| Суставы и скорости | `mipt-main/services/drivers/arms/arms.launch.py` переназначает обратную связь ведомых на `/fl/joint_states` и `/fr/joint_states`. В сообщении должны быть семь уникальных имён `joint1`…`joint6`, `gripper` и конечные значения позиции. Драйвер заполняет `velocity` шестью скоростями моторов в рад/с и нулём для захвата, если свежи все шесть измерений. При пропуске поле может быть пустым. Для исполнения справа нужны фактические скорости. Пропуски приводят к отказу V2. |
| Метки времени | Main ставит в `JointState` более раннюю метку из углов и ширины. Таймер драйвера с периодом 5 мс может повторять исходную метку, которую V2 не засчитывает как новое наблюдение. В V2 по умолчанию возраст данных до 150 мс и разброс четырёх меток до 80 мс. Нужно проверить реальные метки камер и обеих рук в одном времени ROS. |
| Камеры | `/head_camera/color/image_raw` и `/fr_camera/color/image_raw` должны публиковать `sensor_msgs/msg/Image`, 640 × 480, `rgb8` либо `bgr8`. Граф и названия сверены со старым `pi05-inference/robot_bridge.py` и `robot_core.py`. На исторической установке цвет приходил из ROS 1 через `camera-bridge`. |
| Статус | Тот же `/fr/piper` публикует `/fr/arm_status` типа `piper_msgs/msg/PiperStatusMsg`. Нужны нулевые `arm_status` и `err_code`, поля флагов угловых пределов и связи шести моторов. Критерии V2 заданы в `Inputs.report_status`. |
| Разрешение оператора | V2 подписывается на станционный `std_msgs/msg/Bool` с непрерывным актуальным сигналом. В изученных копиях подходящий издатель не обнаружен. `mipt-main/services/safety/safety.py` применяет deadman к скорости базы и пересылает команды рук. Heartbeat в `services/manipulation` относится к тому сервису и не используется клиентом V2. При превышении окна свежести или отзыве разрешения после взвода клиент прекращает попытку. |

Основные реализации проверены по классам и функциям в [V2-клиенте](piper_robot.py) и [контроллере](piper_control.py). SHA-256 файла `services/drivers/arms/piper_sdk_node.py` для локального main — `9eda1bfad3ce8fad509cf24b6aec4cf8085c5f65bf8e97eacc4134834ad2d2f1`, для test — `0d42e7ac469a424ebe73f2943da6aca6d4c7929c4b524a708b9b52f9f96fe3a0`. Для старого `pi05-inference/robot_bridge.py` — `31f7bd6ceb8248b4a69d7bb1718398815ab4b5b7e125278af2fa2cd9051e4d3b`. В историческом дампе установленный драйвер ближе к main и имеет локальное отличие в настройке SDK. Сравните файл внутри активного контейнера и граф ROS, даже если название ветки известно.

## Среда Ubuntu

В историческом дампе хост использовал Ubuntu 20.04.6 с ROS 1 Noetic, а драйвер и клиент ROS 2 работали в Docker. В Dockerfile драйвера база `ros:humble`, установлен SciPy, оверлей собирает `piper_msgs`. V2 использует Python 3.10 или новее. Для штатных сборок Humble на Jammy берите Python 3.10 из среды с импортируемым `rclpy` и тем же оверлеем сообщений. Jammy 22.04 — целевая Ubuntu для пакетов Humble, а базовые версии Python различаются между Jammy и Focal. [Официальная установка Humble](https://github.com/ros2/ros2_documentation/blob/humble/source/Installation/Ubuntu-Install-Debs.rst) · [ROS REP 2000](https://reps.openrobotics.org/rep-2000/#humble-hawksbill-may-2022-may-2027)

На клиенте нужны NumPy, SciPy, Pillow, `grpcio==1.73.1`, `protobuf==6.31.1`, а также `sensor_msgs`, `std_msgs`, `piper_msgs`. Для генерации файлов RPC нужен `grpcio-tools==1.73.1`. FFmpeg используется для экспорта видео после попытки. Проверяйте импорты в той же среде, где будет запускаться клиент. [Окружение PiPER V2](PIPER_V2.md)

## Чтение графа перед пилотом

Запускайте из корня Adaptive_VLA в уже подготовленной среде ROS 2. Команды читают настройки, граф и сообщения. Простой замер `topic hz` измеряет частоту получения сообщений, включая возможные повторы `header.stamp`. Для камер, суставов, статуса и разрешения V2 использует профиль sensor data. [Документация Humble по QoS](https://github.com/ros2/ros2_documentation/blob/humble/source/Concepts/Intermediate/About-Quality-of-Service-Settings.rst)

```bash
cat /etc/os-release
printf 'ROS_DISTRO=%s ROS_DOMAIN_ID=%s RMW_IMPLEMENTATION=%s\n' \
    "${ROS_DISTRO:-}" "${ROS_DOMAIN_ID:-}" "${RMW_IMPLEMENTATION:-}"
"${PIPER_V2_PYTHON:-python3}" -c 'import sys, grpc, numpy, scipy, PIL, rclpy; from google.protobuf import __version__ as pb; from sensor_msgs.msg import Image, JointState; from std_msgs.msg import Bool; from piper_msgs.msg import PiperStatusMsg; assert sys.version_info >= (3, 10); print(sys.executable, sys.version, grpc.__version__, pb, numpy.__version__, scipy.__version__, PIL.__version__)'
bash experiments/real_robot/run_piper_v2.sh probe-driver --discovery-s 5
ros2 topic info -v /fr/joint_ctrl_single
ros2 topic info -v /fr/arm_status
ros2 service list -t
for topic in /fl/joint_states /fr/joint_states; do
    timeout 5s ros2 topic echo "$topic" --once --qos-profile sensor_data
done
for topic in /head_camera/color/image_raw /fr_camera/color/image_raw; do
    timeout 5s ros2 topic echo "$topic" --once --qos-profile sensor_data --no-arr
done
timeout 5s ros2 topic echo /fr/arm_status --once --qos-profile sensor_data
if [[ -n "${PIPER_INTERLOCK:-}" ]]; then
    ros2 topic info -v "$PIPER_INTERLOCK"
    timeout 5s ros2 topic hz "$PIPER_INTERLOCK" --window 30
fi
```

Для исторического контейнера имя было `drivers-arms`, рабочий каталог образа main — `/ws`. Если эти имена подтверждены, снимите идентификатор живого образа и хеши непосредственно внутри него.

```bash
docker inspect -f '{{.State.Running}} {{.Image}}' drivers-arms
docker exec drivers-arms sha256sum /ws/piper_sdk_node.py /ws/arms.launch.py
```

До выезда уточните имя контейнера, его образ, рабочий ROS-домен, совместимость QoS, наличие живых углов и скоростей, источник `PIPER_INTERLOCK` и ответственное лицо. В ходе проверки с владельцем подтвердите отзыв разрешения, аппаратный останов, изоляцию ведущих рук, отсутствие конкурирующего издателя, корректность нуля захвата и удержание при потере публикаций. Драйвер main отбрасывает запоздалые новые команды, а его код не подтверждает физическое торможение или удержание после прекращения потока. Действие аппаратного останова проверяется отдельно. [Порядок запуска и регистрации попыток](STACK_CANS_SESSION.md)
