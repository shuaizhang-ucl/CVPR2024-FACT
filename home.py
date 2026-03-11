import os

def get_project_base():
    src_dir = os.path.dirname(os.path.realpath(__file__))
    return src_dir + "/"


if __name__ == "__main__":
    print(get_project_base())
